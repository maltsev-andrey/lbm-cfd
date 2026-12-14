#!/usr/bin/env python3
"""
verification.py - phase V: scientific verification studies.

Four studies, each preparing run directories, executing the solver
binary, analyzing the output and writing a CSV + figure into
../runs/verification/. The numbers feed docs/verification.md.

  tg        Taylor-Green effective-viscosity order study.
            Periodic TG vortex at N = 32..256; a probe at the uy
            antinode decays as exp(-2 nu_eff k^2 t); nu_eff from a
            log-linear fit, error vs nominal, observed order from
            consecutive grid pairs.

  cavity    Lid-driven cavity Richardson study at Re 100,
            N = 64/128/256. Scalar observables (min u on the vertical
            centerline, min and max v on the horizontal centerline),
            observed order p = log2(|q1-q2| / |q2-q3|) and Richardson
            extrapolation.

  cylinder  Grid convergence of the Karman street at Re 100:
            D = 20/40/80 cells at fixed domain 30D x 16D. St from the
            zero-crossing estimator (analyze_cylinder.measure_st).

  ma        Compressibility sensitivity: D = 40 cylinder at
            u_in = 0.05 vs 0.10 (Ma 0.087 vs 0.173). St shift
            quantifies the Ma bias documented in phase 4.

Usage (from src/, venv active; binary = lbm_solver on the GPU host,
lbm_solver_cpu elsewhere):
  python verification.py all      --bin ./lbm_solver
  python verification.py tg       --bin ./lbm_solver
  python verification.py cavity   --bin ./lbm_solver [--sizes 64,128,256]
  python verification.py cylinder --bin ./lbm_solver [--ds 20,40,80]
  python verification.py ma       --bin ./lbm_solver
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lbm_ref import LBM2D, CS2, CX, CY
from compare_vs_ref import write_case
from prepare_cylinder import build_case
from analyze_cylinder import measure_st, st_reference

OUT = Path("../runs/verification")


# ------------------------------------------------------------------ helpers

def run_solver(binary, rundir):
    t0 = time.time()
    res = subprocess.run([str(binary), str(rundir)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"solver failed in {rundir}:\n{res.stderr}")
        sys.exit(1)
    line = res.stdout.strip()
    mlups = float(line.split("mlups=")[1]) if "mlups=" in line else 0.0
    return time.time() - t0, mlups


def fresh_dir(d):
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)
    return d


def macroscopic_from_fout(rundir, ny, nx):
    f = np.fromfile(Path(rundir) / "f_out.bin",
                    dtype=np.float64).reshape(9, ny, nx)
    rho = f.sum(axis=0)
    ux = np.zeros_like(rho)
    uy = np.zeros_like(rho)
    for i in range(9):
        ux += CX[i] * f[i]
        uy += CY[i] * f[i]
    return rho, ux / rho, uy / rho


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"written: {path}")


# ------------------------------------------------------- Taylor-Green study

def _tg_one(binary, outdir, n, u0, tau, tag):
    nu = CS2 * (tau - 0.5)
    k = 2.0 * np.pi / n
    rate = 2.0 * nu * k * k                      # amplitude decay rate
    nsteps = int(np.ceil(4.0 / rate))            # ~4 e-folds
    pe = max(10, nsteps // 400)
    x = np.arange(n)
    X, Y = np.meshgrid(x, x)
    ux = -u0 * np.cos(k * X) * np.sin(k * Y)
    uy = u0 * np.sin(k * X) * np.cos(k * Y)
    rho = 1.0 - (3.0 * u0 ** 2 / 4.0) * (np.cos(2 * k * X)
                                         + np.cos(2 * k * Y))
    sim = LBM2D(n, n, tau=tau)
    sim.init_state(rho, ux, uy)
    d = fresh_dir(outdir / tag)
    write_case(d, sim, nsteps, probe_every=pe,
               probes=[(n // 4, 0)])              # uy antinode
    wall, mlups = run_solver(binary, d)
    data = np.genfromtxt(d / "probes.csv", delimiter=",", names=True)
    t, s = data["step"], data["uy0"]
    mask = (s > u0 * np.exp(-3.5)) & (t > 0.05 * nsteps)
    slope = np.polyfit(t[mask], np.log(s[mask]), 1)[0]
    nu_eff = -slope / (2.0 * k * k)
    return nu_eff, abs(nu_eff - nu) / nu, nsteps, wall, mlups


def cmd_tg(binary, sizes=(32, 64, 128, 256)):
    """Two scalings: acoustic (u0 fixed, Ma floor becomes visible) and
    diffusive (u0 ~ 1/N, spatial and Ma errors drop together -> clean
    second order). The contrast is itself a verification result."""
    print("== Taylor-Green effective-viscosity order study ==")
    outdir = OUT / "tg"
    outdir.mkdir(parents=True, exist_ok=True)
    tau, u0_base, n0 = 0.8, 0.04, 32
    nu = CS2 * (tau - 0.5)
    rows = []
    for scaling in ("acoustic", "diffusive"):
        print(f"  -- {scaling} scaling "
              f"({'u0=0.04 fixed' if scaling == 'acoustic' else 'u0 ~ 1/N'})")
        for n in sizes:
            u0 = u0_base if scaling == "acoustic" else u0_base * n0 / n
            nu_eff, err, nsteps, wall, mlups = _tg_one(
                binary, outdir, n, u0, tau, f"{scaling}_n{n}")
            rows.append([scaling, n, u0, nsteps, nu_eff, nu, err,
                         wall, mlups])
            print(f"  N={n:4d} u0={u0:.5f}: nu_eff={nu_eff:.8f} "
                  f"err={err:.3e} ({nsteps} steps, {wall:.1f} s)")
        errs = [r[6] for r in rows if r[0] == scaling]
        ns = [r[1] for r in rows if r[0] == scaling]
        for i in range(1, len(errs)):
            print(f"    order N={ns[i-1]}->{ns[i]}: "
                  f"p={np.log2(errs[i-1] / errs[i]):.2f}")
    write_csv(outdir / "tg_results.csv",
              ["scaling", "N", "u0", "nsteps", "nu_eff", "nu_nominal",
               "rel_err", "wall_s", "mlups"], rows)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for scaling, style in (("acoustic", "o-"), ("diffusive", "s-")):
        errs = [r[6] for r in rows if r[0] == scaling]
        ns = [r[1] for r in rows if r[0] == scaling]
        ax.loglog(ns, errs, style, label=f"{scaling} scaling")
    ns_f = np.array(sizes, dtype=float)
    ref = errs[0] * (ns_f / ns_f[0]) ** -2
    ax.loglog(sizes, ref, "k--", lw=0.8, label="slope -2")
    ax.set_xlabel("N")
    ax.set_ylabel("|nu_eff - nu| / nu")
    ax.set_title("Taylor-Green: effective viscosity convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "tg_order.png", dpi=150)
    print(f"figure: {outdir / 'tg_order.png'}")


# ------------------------------------------- Poiseuille order study

def cmd_poiseuille(binary, sizes=(8, 16, 32, 64)):
    """Straight-wall boundary order: force-driven channel at fixed tau
    (diffusive scaling, u_max ~ 1/N), error vs the analytic parabola
    with the no-slip plane at half-link. Together with the TG (no
    walls) and cavity (corners) studies this isolates where the
    observed order is lost. Runs the Python reference directly - the
    grids are tiny and the binary is bit-identical anyway."""
    print("== Poiseuille straight-wall order study ==")
    outdir = OUT / "poiseuille"
    outdir.mkdir(parents=True, exist_ok=True)
    tau = 0.596
    nu = CS2 * (tau - 0.5)
    rows = []
    for n in sizes:
        umax = 0.04 * sizes[0] / n
        g = 8.0 * nu * umax / (n * n)
        nx, ny = 4, n + 2
        solid = np.zeros((ny, nx), dtype=bool)
        solid[0, :] = solid[-1, :] = True
        sim = LBM2D(nx, ny, tau=tau, solid=solid, force=(g, 0.0))
        prev = None
        while True:
            sim.run(2000)
            _, ux, _ = sim.macroscopic()
            prof = ux[1:-1, 0].copy()
            if prev is not None and np.abs(prof - prev).max() < 1e-12 * umax:
                break
            prev = prof
        y = np.arange(1, ny - 1, dtype=np.float64)
        ua = g / (2.0 * nu) * (y - 0.5) * (ny - 1.5 - y)
        err = np.abs(prof - ua).max() / ua.max()
        rows.append([n, tau, umax, sim.steps, err])
        print(f"  N={n:3d}: steps={sim.steps:7d} rel_err={err:.3e}")
    errs = [r[4] for r in rows]
    for i in range(1, len(rows)):
        print(f"  order N={rows[i-1][0]}->{rows[i][0]}: "
              f"p={np.log2(errs[i-1] / errs[i]):.2f}")
    write_csv(outdir / "poiseuille_order.csv",
              ["N", "tau", "u_max", "steps", "rel_err"], rows)


# ---------------------------------------------------- cavity Richardson

def _refine_extremum(x, f, i):
    """Value of the extremum from a 3-point parabola around sample i,
    removing the O(h^2)-location sampling noise of the discrete min/max."""
    if i == 0 or i == len(f) - 1:
        return float(f[i])
    a, b, c = f[i - 1], f[i], f[i + 1]
    denom = a - 2.0 * b + c
    if denom == 0.0:
        return float(b)
    return float(b - 0.125 * (a - c) ** 2 / denom)


def _cavity_one(binary, outdir, n, u_lid, re, t_star, tag,
                lid="uniform"):
    from cavity import centerline_profiles
    nu = u_lid * n / re
    tau = 3.0 * nu + 0.5
    ny = nx = n + 2
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = solid[-1, :] = True
    solid[:, 0] = solid[:, -1] = True
    wall_ux = np.zeros((ny, nx))
    if lid == "uniform":
        wall_ux[-1, :] = u_lid
    else:                                   # regularized: zero at corners
        xl = np.clip((np.arange(nx) - 0.5) / n, 0.0, 1.0)
        wall_ux[-1, :] = u_lid * 16.0 * xl ** 2 * (1.0 - xl) ** 2
    sim = LBM2D(nx, ny, tau=tau, solid=solid, wall_ux=wall_ux)
    nsteps = int(t_star * n / u_lid)
    d = fresh_dir(outdir / tag)
    write_case(d, sim, nsteps)
    wall, mlups = run_solver(binary, d)
    _, ux, uy = macroscopic_from_fout(d, ny, nx)
    ux = np.where(sim.fluid, ux, 0.0)
    uy = np.where(sim.fluid, uy, 0.0)
    y, u, x, v = centerline_profiles(ux, uy, n, u_lid)
    scal = {"u_min": _refine_extremum(y, u, int(np.argmin(u))),
            "v_min": _refine_extremum(x, v, int(np.argmin(v))),
            "v_max": _refine_extremum(x, v, int(np.argmax(v))),
            "u_center": float(np.interp(0.5, y, u))}
    return scal, tau, nsteps, wall, mlups, (y, u, x, v)


def cmd_cavity(binary, sizes=(64, 128, 256)):
    """Two scalings at fixed Re=100. Acoustic: u_lid=0.1 on every grid,
    so tau varies with N and the tau-dependent bounce-back wall offset
    contaminates the observed order. Diffusive: u_lid ~ 1/N keeps tau
    constant across grids (and shrinks Ma with resolution), exposing
    the scheme's true order. The contrast mirrors the TG study."""
    print("== Lid-driven cavity Richardson study, Re=100 ==")
    outdir = OUT / "cavity"
    outdir.mkdir(parents=True, exist_ok=True)
    re, u0, n0, t_star = 100.0, 0.1, sizes[0], 60.0
    scalars = ("u_min", "v_min", "v_max", "u_center")
    notes = {
        "acoustic": "u=0.1 fixed, tau varies, uniform lid",
        "diffusive": "u ~ 1/N, tau fixed, uniform lid",
        "regularized": "u ~ 1/N, tau fixed, smooth lid 16x^2(1-x)^2",
    }
    rows, profiles = [], {}
    for scaling in ("acoustic", "diffusive", "regularized"):
        print(f"  -- {scaling} series ({notes[scaling]})")
        series = []
        for n in sizes:
            u_lid = u0 if scaling == "acoustic" else u0 * n0 / n
            scal, tau, nsteps, wall, mlups, prof = _cavity_one(
                binary, outdir, n, u_lid, re, t_star,
                f"{scaling}_n{n}",
                lid="regularized" if scaling == "regularized"
                else "uniform")
            if scaling == "acoustic":
                profiles[n] = prof
            series.append(scal)
            rows.append([scaling, n, u_lid, tau, nsteps,
                         scal["u_min"], scal["v_min"], scal["v_max"],
                         scal["u_center"], wall, mlups])
            print(f"  N={n:4d} u={u_lid:.4f} tau={tau:.3f}: " +
                  " ".join(f"{k}={scal[k]:.6f}" for k in scalars) +
                  f" ({wall:.1f} s)")
        if len(series) >= 3:
            print(f"  Richardson ({scaling}):")
            for name in scalars:
                q1, q2, q3 = (series[-3][name], series[-2][name],
                              series[-1][name])
                p = np.log2(abs(q1 - q2) / abs(q2 - q3))
                qext = q3 + (q3 - q2) / (2.0 ** p - 1.0)
                print(f"    {name}: p_obs={p:.2f}, "
                      f"extrapolated={qext:.6f}, finest={q3:.6f}")
    write_csv(outdir / "cavity_convergence.csv",
              ["scaling", "N", "u_lid", "tau", "nsteps", "u_min",
               "v_min", "v_max", "u_center", "wall_s", "mlups"], rows)

    from cavity import GHIA_Y, GHIA_U, GHIA_X, GHIA_V
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for n in sizes:
        y, u, x, v = profiles[n]
        axes[0].plot(u, y, lw=1.0, label=f"N={n}")
        axes[1].plot(x, v, lw=1.0)
    axes[0].plot(GHIA_U[100], GHIA_Y, "ko", ms=4, mfc="none", label="Ghia")
    axes[1].plot(GHIA_X, GHIA_V[100], "ko", ms=4, mfc="none")
    axes[0].set_xlabel("u / U"); axes[0].set_ylabel("y / L")
    axes[1].set_xlabel("x / L"); axes[1].set_ylabel("v / U")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Cavity Re=100: grid convergence of centerline profiles")
    fig.tight_layout()
    fig.savefig(outdir / "cavity_convergence.png", dpi=150)
    print(f"figure: {outdir / 'cavity_convergence.png'}")


# ------------------------------------------------- cylinder grid study

def _cylinder_run(binary, outdir, d, u_in, tag):
    pe = max(5, int(round(25 * d / 40.0 * (0.1 / u_in))))
    rd = fresh_dir(outdir / tag)
    build_case(rd, re=100.0, d=d, u_in=u_in, probe_every=pe, frame_every=0)
    wall, mlups = run_solver(binary, rd)
    r = measure_st(rd)
    st = r["st"]
    print(f"  {tag}: St={st if st else float('nan'):.4f} "
          f"(+-{r.get('st_std', 0.0):.4f}, {r['n_periods']} periods, "
          f"amp {r['amp_rel']:.1%} U, {wall:.0f} s, {mlups:.0f} MLUPS)")
    return r, wall, mlups


def cmd_cylinder(binary, ds=(20, 40, 80)):
    print("== Cylinder grid convergence, Re=100, u_in=0.1 ==")
    outdir = OUT / "cylinder"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in ds:
        r, wall, mlups = _cylinder_run(binary, outdir, d, 0.1, f"d{d}")
        rows.append([d, 30 * d, 16 * d, r["st"], r.get("st_std", 0.0),
                     r["n_periods"], r["amp_rel"], wall, mlups])
    st_ref = st_reference(100.0)
    print(f"  unbounded reference (Fey 1998): {st_ref:.4f}")
    if len(rows) >= 3 and all(r[3] for r in rows):
        d1 = abs(rows[0][3] - rows[1][3])
        d2 = abs(rows[1][3] - rows[2][3])
        if d2 > 0:
            print(f"  St observed order: p={np.log2(d1 / d2):.2f} "
                  f"(indicative; staircase geometry changes between grids)")
    write_csv(outdir / "cylinder_convergence.csv",
              ["D", "nx", "ny", "St", "St_std", "n_periods", "amp_rel",
               "wall_s", "mlups"], rows)


# ------------------------------------------------------ Mach sensitivity

def cmd_ma(binary, u_values=(0.05, 0.1)):
    print("== Compressibility (Ma) sensitivity, D=40, Re=100 ==")
    outdir = OUT / "ma"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for u in u_values:
        r, wall, mlups = _cylinder_run(binary, outdir, 40, u,
                                       f"u{u:.2f}".replace(".", "p"))
        ma = u / np.sqrt(CS2)
        rows.append([u, ma, r["st"], r.get("st_std", 0.0),
                     r["amp_rel"], wall, mlups])
    write_csv(outdir / "ma_sensitivity.csv",
              ["u_in", "Ma", "St", "St_std", "amp_rel", "wall_s",
               "mlups"], rows)
    if len(rows) == 2 and rows[0][2] and rows[1][2]:
        print(f"  St(Ma={rows[0][1]:.3f}) = {rows[0][2]:.4f}, "
              f"St(Ma={rows[1][1]:.3f}) = {rows[1][2]:.4f}, "
              f"shift {rows[1][2] - rows[0][2]:+.4f}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["tg", "poiseuille", "cavity",
                                      "cylinder", "ma", "all"])
    ap.add_argument("--bin", default="./lbm_solver")
    ap.add_argument("--sizes", default=None,
                    help="cavity sizes, e.g. 64,128,256")
    ap.add_argument("--ds", default=None,
                    help="cylinder diameters, e.g. 20,40,80")
    args = ap.parse_args()
    binary = Path(args.bin).resolve()
    if not binary.exists():
        print(f"binary not found: {binary}")
        sys.exit(2)

    if args.study in ("tg", "all"):
        cmd_tg(binary)
    if args.study in ("poiseuille", "all"):
        cmd_poiseuille(binary)
    if args.study in ("cavity", "all"):
        sizes = tuple(int(s) for s in args.sizes.split(",")) \
            if args.sizes else (64, 128, 256)
        cmd_cavity(binary, sizes)
    if args.study in ("cylinder", "all"):
        ds = tuple(int(s) for s in args.ds.split(",")) \
            if args.ds else (20, 40, 80)
        cmd_cylinder(binary, ds)
    if args.study in ("ma", "all"):
        cmd_ma(binary)


if __name__ == "__main__":
    main()
