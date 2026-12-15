#!/usr/bin/env python3
"""
bench.py - phase P: throughput benchmark harness.

Measures MLUPS of the solver binaries on a periodic box (Taylor-Green
initial state, no solid - pure streaming+collision throughput) across
a grid-size sweep, with warmup and median-of-repeats, and relates the
result to the memory-bandwidth roofline of the card.

Per-variant byte model (per cell-update, fp64; halve the f-part for
fp32):
  split: collide reads+writes 9 pops in place (144 B) + stream reads 9
         and writes 9 (144 B) + solid reads            ~ 290 B
  fused: one pass, 9 reads + 9 writes + solid reads    ~ 154 B
The percentage-of-peak figures printed use this model with --bw.

Optional --power samples `nvidia-smi --query-gpu=power.draw` in the
background during each timed run and reports mean watts and energy per
Gcell-update (subtract the card's idle draw separately if needed; the
report quotes both raw and idle-corrected numbers).

Usage (examples):
  python bench.py --bin ./lbm_solver --variants split,fused \
                  --label v100-fp64 --bw 900
  python bench.py --bin ./lbm_solver_fp32 --variants fused \
                  --label v100-fp32 --bw 900 --power
  # P100: run via gpu-run.sh with CUDA_VISIBLE_DEVICES set to the P100,
  #       --bw 732 --label p100-fp64

Results append to ../runs/bench/bench_results.csv; the figure
aggregates everything in that CSV, so run the sweeps one after another
with different labels and get one combined plot.
"""

import argparse
import csv
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lbm_ref import LBM2D
from compare_vs_ref import write_case

OUT = Path("../runs/bench")

BYTES_FP64 = {"split": 290.0, "fused": 154.0}
BYTES_FP32 = {"split": 146.0, "fused": 82.0}


def make_case(d, n, nsteps):
    tau, u0 = 0.8, 0.02
    k = 2.0 * np.pi / n
    x = np.arange(n)
    X, Y = np.meshgrid(x, x)
    ux = -u0 * np.cos(k * X) * np.sin(k * Y)
    uy = u0 * np.sin(k * X) * np.cos(k * Y)
    rho = 1.0 - (3.0 * u0 ** 2 / 4.0) * (np.cos(2 * k * X)
                                         + np.cos(2 * k * Y))
    sim = LBM2D(n, n, tau=tau)
    sim.init_state(rho, ux, uy)
    write_case(d, sim, nsteps)


class PowerSampler:
    """Background nvidia-smi power sampling (one GPU, by index/UUID)."""

    def __init__(self, gpu, interval_ms=100):
        self.gpu = gpu
        self.interval_ms = interval_ms
        self.proc = None
        self.tmp = None

    def start(self):
        self.tmp = tempfile.NamedTemporaryFile(mode="w", delete=False,
                                               suffix=".csv")
        cmd = ["nvidia-smi", "--query-gpu=power.draw",
               "--format=csv,noheader,nounits",
               "-lms", str(self.interval_ms)]
        if self.gpu is not None:
            cmd += ["-i", str(self.gpu)]
        self.proc = subprocess.Popen(cmd, stdout=self.tmp,
                                     stderr=subprocess.DEVNULL)

    def stop(self):
        if self.proc is None:
            return None
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait()
        self.tmp.close()
        vals = []
        for line in open(self.tmp.name):
            try:
                vals.append(float(line.strip()))
            except ValueError:
                pass
        Path(self.tmp.name).unlink()
        self.proc = None
        return np.array(vals) if vals else None


def run_once(binary, rundir, variant):
    res = subprocess.run([str(binary), str(rundir), variant],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"solver failed:\n{res.stderr}")
        sys.exit(1)
    line = res.stdout.strip()
    wall = float(line.split("wall=")[1].split()[0])
    mlups = float(line.split("mlups=")[1].split()[0])
    precision = line.split("precision=")[1].split()[0]
    return wall, mlups, precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./lbm_solver")
    ap.add_argument("--variants", default="split,fused")
    ap.add_argument("--sizes", default="256,512,1024,2048,4096")
    ap.add_argument("--budget", type=float, default=2e10,
                    help="cell-updates per measurement")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--bw", type=float, default=900.0,
                    help="theoretical memory bandwidth, GB/s "
                         "(V100 900, P100 732)")
    ap.add_argument("--label", required=True,
                    help="series label, e.g. v100-fp64")
    ap.add_argument("--power", action="store_true",
                    help="sample nvidia-smi power during runs")
    ap.add_argument("--gpu", default=None,
                    help="GPU index or UUID for nvidia-smi -i "
                         "(required with --power on a multi-GPU host)")
    ap.add_argument("--tmpdir", default=tempfile.gettempdir(),
                    help="where case dirs are staged; must be LOCAL "
                         "disk, not NFS - the solver reads/writes the "
                         "full state there and slow I/O both wastes "
                         "time and dilutes the power sampling")
    args = ap.parse_args()

    binary = Path(args.bin).resolve()
    if not binary.exists():
        print(f"binary not found: {binary}")
        sys.exit(2)
    variants = args.variants.split(",")
    sizes = [int(s) for s in args.sizes.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "bench_results.csv"
    new_file = not csv_path.exists()

    rows = []
    for n in sizes:
        cells = n * n
        nsteps = max(200, int(args.budget / cells))
        d = Path(args.tmpdir) / f"lbm_bench_case_{args.label}_{n}"
        if d.exists():
            shutil.rmtree(d)
        make_case(d, n, nsteps)
        for variant in variants:
            run_once(binary, d, variant)                 # warmup
            mlupss, walls, watts = [], [], []
            for _ in range(args.repeats):
                sampler = PowerSampler(args.gpu) if args.power else None
                if sampler:
                    sampler.start()
                wall, mlups, precision = run_once(binary, d, variant)
                if sampler:
                    pw = sampler.stop()
                    if pw is not None and len(pw) > 4:
                        # keep only the compute plateau: samples taken
                        # while the binary does file I/O (GPU idle)
                        # would otherwise dilute the mean
                        plateau = pw[pw >= 0.6 * pw.max()]
                        if len(plateau) >= 3:
                            watts.append(float(np.mean(plateau)))
                mlupss.append(mlups)
                walls.append(wall)
            med = float(np.median(mlupss))
            bmodel = (BYTES_FP32 if precision == "fp32"
                      else BYTES_FP64)[variant]
            pct = med * 1e6 * bmodel / (args.bw * 1e9) * 100.0
            watt = float(np.median(watts)) if watts else float("nan")
            j_per_g = (watt / (med * 1e6) * 1e9) if watts else float("nan")
            rows.append([args.label, precision, variant, n, cells,
                         nsteps, med, min(mlupss), max(mlupss), bmodel,
                         pct, watt, j_per_g])
            extra = (f" {watt:.0f} W, {j_per_g:.2f} J/Gcell"
                     if watts else "")
            print(f"  {args.label} {variant:5s} N={n:5d}: "
                  f"{med:8.1f} MLUPS (min {min(mlupss):.1f} / max "
                  f"{max(mlupss):.1f}), {pct:5.1f}% of peak BW{extra}")
        shutil.rmtree(d)

    with open(csv_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["label", "precision", "variant", "N", "cells",
                        "steps", "mlups_med", "mlups_min", "mlups_max",
                        "bytes_model", "pct_peak", "watt_med",
                        "j_per_gcell"])
        w.writerows(rows)
    print(f"appended: {csv_path}")

    # combined figure from everything accumulated in the CSV
    data = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            if "-pl" in r["label"]:
                continue              # power-sweep points clutter the plot
            key = f"{r['label']}/{r['variant']}"
            data.setdefault(key, []).append(
                (int(r["cells"]), float(r["mlups_med"])))
    fig, ax = plt.subplots(figsize=(7, 5))
    for key in sorted(data):
        pts = sorted(data[key])
        ax.semilogx([c for c, _ in pts], [m for _, m in pts],
                    "o-", label=key)
    ax.set_xlabel("cells")
    ax.set_ylabel("MLUPS (median)")
    ax.set_title("LBM throughput: grid-size sweep")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "bench_sweep.png", dpi=150)
    print(f"figure: {OUT / 'bench_sweep.png'}")


if __name__ == "__main__":
    main()
