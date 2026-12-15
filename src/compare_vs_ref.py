#!/usr/bin/env python3
"""
compare_vs_ref.py - phase 3 bit-identity harness: solver binary vs lbm_ref.py.

For each case: build the initial state with lbm_ref.LBM2D, dump it to a run
directory, advance it with the solver binary and with the Python reference
for the same number of steps, and require max|f_bin - f_ref| == 0.0 exactly.

The contract holds for the GPU build (nvcc -O3 -fmad=false, fp64) and for
the CPU build (g++ -O2 -ffp-contract=off); both execute the same arithmetic
in the same order as lbm_ref.py.

Usage:
  python compare_vs_ref.py --bin ./lbm_solver          # on the GPU host
  python compare_vs_ref.py --bin ./lbm_solver_cpu      # anywhere
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from lbm_ref import LBM2D, CS2


# ------------------------------------------------------------ case builders

def case_uniform():
    return LBM2D(32, 32, tau=0.8), 50


def case_taylor_green():
    n, tau, u0 = 64, 0.8, 0.04
    k = 2.0 * np.pi / n
    x = np.arange(n)
    X, Y = np.meshgrid(x, x)
    ux = -u0 * np.cos(k * X) * np.sin(k * Y)
    uy = u0 * np.sin(k * X) * np.cos(k * Y)
    rho = 1.0 - (3.0 * u0 * u0 / 4.0) * (np.cos(2 * k * X) + np.cos(2 * k * Y))
    sim = LBM2D(n, n, tau=tau)
    sim.init_state(rho, ux, uy)
    return sim, 500


def case_poiseuille():
    nx, nf = 8, 32
    ny = nf + 2
    tau = 1.0
    nu = CS2 * (tau - 0.5)
    gx = 0.05 * 8.0 * nu / (nf * nf)
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = solid[-1, :] = True
    return LBM2D(nx, ny, tau=tau, solid=solid, force=(gx, 0.0)), 2000


def case_couette():
    nx, nf = 8, 32
    ny = nf + 2
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = solid[-1, :] = True
    wall_ux = np.zeros((ny, nx))
    wall_ux[-1, :] = 0.05
    return LBM2D(nx, ny, tau=1.0, solid=solid, wall_ux=wall_ux), 2000


def case_io_channel():
    nx, ny = 64, 32
    sim = LBM2D(nx, ny, tau=0.7, bc_x="io", u_in=0.08)
    rho = np.ones((ny, nx))
    ux = np.full((ny, nx), 0.08)
    sim.init_state(rho, ux, np.zeros((ny, nx)))
    return sim, 500


def case_io_cylinder():
    nx, ny, d, u_in, re = 96, 48, 12, 0.08, 60
    nu = u_in * d / re
    tau = 3.0 * nu + 0.5
    xc, yc = 24.0, (ny - 1) / 2.0
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    solid = (X - xc) ** 2 + (Y - yc) ** 2 <= (d / 2.0) ** 2
    sim = LBM2D(nx, ny, tau=tau, solid=solid, bc_x="io", u_in=u_in)
    rho = np.ones((ny, nx))
    ux = np.where(solid, 0.0, u_in)
    uy = np.where(solid, 0.0, 0.1 * u_in * np.sin(2 * np.pi * X / nx))
    sim.init_state(rho, ux, uy)
    return sim, 400


def case_cavity():
    n, re, u_lid = 64, 100, 0.1
    nu = u_lid * n / re
    tau = 3.0 * nu + 0.5
    ny = nx = n + 2
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = solid[-1, :] = True
    solid[:, 0] = solid[:, -1] = True
    wall_ux = np.zeros((ny, nx))
    wall_ux[-1, :] = u_lid
    return LBM2D(nx, ny, tau=tau, solid=solid, wall_ux=wall_ux), 1000


CASES = [
    ("uniform", case_uniform),
    ("taylor-green", case_taylor_green),
    ("poiseuille", case_poiseuille),
    ("couette", case_couette),
    ("cavity-re100", case_cavity),
    ("io-channel", case_io_channel),
    ("io-cylinder", case_io_cylinder),
]


# ------------------------------------------------------------------ harness

def write_case(d, sim, nsteps, frame_every=0, probe_every=0, probes=()):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "params.txt", "w") as fh:
        fh.write(f"nx {sim.nx}\nny {sim.ny}\ntau {sim.tau!r}\n"
                 f"gx {sim.gx!r}\ngy {sim.gy!r}\nrho0 {sim.rho0!r}\n"
                 f"nsteps {nsteps}\n"
                 f"bc_x {1 if sim.bc_x == 'io' else 0}\n"
                 f"u_in {sim.u_in!r}\n"
                 f"frame_every {frame_every}\nprobe_every {probe_every}\n")
        for px, py in probes:
            fh.write(f"probe {int(px)} {int(py)}\n")
    sim.f.astype(np.float64).tofile(d / "f_in.bin")
    sim.solid.astype(np.uint8).tofile(d / "solid.bin")
    sim.wall_ux.astype(np.float64).tofile(d / "wall_ux.bin")
    sim.wall_uy.astype(np.float64).tofile(d / "wall_uy.bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./lbm_solver",
                    help="solver binary to test")
    ap.add_argument("--variant", choices=["split", "fused"],
                    default="split", help="kernel variant to test")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="max allowed |diff| (0 = bit-exact; use for "
                         "fp32 builds, e.g. 1e-4)")
    ap.add_argument("--workdir", default="../runs/compare")
    args = ap.parse_args()

    binary = Path(args.bin).resolve()
    if not binary.exists():
        print(f"binary not found: {binary}")
        sys.exit(2)
    workdir = Path(args.workdir)

    all_ok = True
    for name, builder in CASES:
        sim, nsteps = builder()
        d = workdir / name
        if d.exists():
            shutil.rmtree(d)
        write_case(d, sim, nsteps)

        res = subprocess.run([str(binary), str(d), args.variant],
                             capture_output=True, text=True)
        if res.returncode != 0:
            print(f"{name}: solver failed\n{res.stderr}")
            all_ok = False
            continue
        solver_line = res.stdout.strip()

        f_bin = np.fromfile(d / "f_out.bin",
                            dtype=np.float64).reshape(sim.f.shape)
        sim.run(nsteps)
        diff = np.abs(sim.f - f_bin).max()
        ok = diff == 0.0 if args.tol == 0.0 else diff <= args.tol
        all_ok = all_ok and ok
        print(f"{name}: {nsteps} steps, max|diff|={diff:.3e} "
              f"[{solver_line}] ... {'PASS' if ok else 'FAIL'}")

    label = ("bit-identity" if args.tol == 0.0
             else f"tolerance {args.tol:g}")
    print(f"{label} ({args.variant}):",
          "CONFIRMED" if all_ok else "BROKEN")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
