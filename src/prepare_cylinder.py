#!/usr/bin/env python3
"""
prepare_cylinder.py - phase 4: build the cylinder vortex-street run dir.

Flow past a circular cylinder at Re = U D / nu. Open domain in x
(Zou/He inlet, outflow), periodic in y (domain height 16 D keeps the
blockage effect small). The cylinder is a staircase solid mask under
full-way bounce-back. Symmetry is broken by a small transverse
perturbation in the initial state, otherwise shedding onset takes
much longer.

Default (production, GPU): Re=100, D=40, 1200x640, 60000 steps
(150 D/U), probes every 25 steps, frames every 240 steps (~250 frames
for the phase 5 video, float32 ux+uy, ~6 MB each).

--quick: D=16, 480x256, frames off - small enough to run on the CPU
build for an end-to-end check of the whole chain including Strouhal.

Probes (wake centerline and off-axis):
  p0: (xc + 3D, yc)   - primary Strouhal gauge
  p1: (xc + 5D, yc+D)
  p2: (xc + 8D, yc)

Usage:
  python prepare_cylinder.py [--quick] [--re 100] [--outdir ...]
then:
  ./lbm_solver <outdir>
  python analyze_cylinder.py <outdir>
"""

import argparse
from pathlib import Path

import numpy as np

from lbm_ref import LBM2D
from compare_vs_ref import write_case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--quick", action="store_true",
                    help="small CPU-sized case (D=16, no frames)")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    u_in = 0.1
    if args.quick:
        d, probe_every, frame_every = 16, 10, 0
    else:
        d, probe_every, frame_every = 40, 25, 240
    nx, ny = 30 * d, 16 * d
    xc, yc = 8.0 * d, (ny - 1) / 2.0
    nu = u_in * d / args.re
    tau = 3.0 * nu + 0.5
    t_total = 150.0                       # in D/U units
    nsteps = int(t_total * d / u_in)

    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    solid = (X - xc) ** 2 + (Y - yc) ** 2 <= (d / 2.0) ** 2
    sim = LBM2D(nx, ny, tau=tau, solid=solid, bc_x="io", u_in=u_in)
    rho = np.ones((ny, nx))
    ux = np.where(solid, 0.0, u_in)
    uy = np.where(solid, 0.0, 0.1 * u_in * np.sin(2 * np.pi * X / nx))
    sim.init_state(rho, ux, uy)

    yc_i = int(round(yc))
    probes = [(int(xc + 3 * d), yc_i),
              (int(xc + 5 * d), yc_i + d),
              (int(xc + 8 * d), yc_i)]

    outdir = Path(args.outdir if args.outdir else
                  f"../runs/cylinder_re{int(args.re)}" +
                  ("_quick" if args.quick else ""))
    write_case(outdir, sim, nsteps,
               frame_every=frame_every, probe_every=probe_every,
               probes=probes)
    with open(outdir / "meta.txt", "w") as fh:
        fh.write(f"re {args.re}\nd {d}\nu_in {u_in}\ntau {tau!r}\n"
                 f"xc {xc}\nyc {yc}\nnsteps {nsteps}\n"
                 f"probe_every {probe_every}\n")

    print(f"run dir: {outdir}")
    print(f"  Re={args.re} D={d} grid {nx}x{ny} tau={tau:.4f} "
          f"nsteps={nsteps} (t*={t_total:.0f} D/U)")
    print(f"  probes {probes} every {probe_every}, frames every "
          f"{frame_every if frame_every else 'off'}")
    print(f"next: ./lbm_solver {outdir} && "
          f"python analyze_cylinder.py {outdir}")


if __name__ == "__main__":
    main()
