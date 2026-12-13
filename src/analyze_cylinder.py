#!/usr/bin/env python3
"""
analyze_cylinder.py - phase 4: Strouhal number from the wake probes.

Reads <run>/probes.csv and <run>/meta.txt, takes the transverse
velocity uy at probe 0 (wake centerline, x = xc + 3D), discards the
first 40% of the record as transient, and finds the shedding frequency
as the peak of the Hann-windowed FFT (with parabolic interpolation
around the peak bin). St = f D / U.

Reference: the Fey-Koenig-Eckelmann (1998) correlation for an
unbounded circular cylinder in the laminar shedding regime
(47 < Re < 180):  St(Re) = 0.2665 - 1.0175 / sqrt(Re)
At Re=100 this gives St = 0.1648. Our setup differs (periodic domain
of height 16 D, staircase cylinder, Ma = 0.17), so acceptance is
|St - St_ref| / St_ref < 15%, with the exact numbers reported.

Usage: python analyze_cylinder.py <run_dir>
"""

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_meta(path):
    meta = {}
    for line in open(path):
        k, v = line.split()
        meta[k] = float(v)
    return meta


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_cylinder.py <run_dir>")
        sys.exit(2)
    run = Path(sys.argv[1])
    meta = read_meta(run / "meta.txt")
    d, u_in = meta["d"], meta["u_in"]
    re = meta["re"]

    data = np.genfromtxt(run / "probes.csv", delimiter=",", names=True)
    steps = data["step"]
    uy = data["uy0"]
    dt_sample = steps[1] - steps[0]

    # drop the transient, detrend
    i0 = int(0.4 * len(uy))
    sig = uy[i0:] - uy[i0:].mean()
    t_tail = steps[i0:]

    amp = sig.std()
    print(f"probe 0 uy: {len(sig)} samples in analysis window, "
          f"std={amp:.3e} ({amp / u_in:.1%} of U)")
    if amp < 1e-3 * u_in:
        print("no shedding detected (amplitude below 0.1% of U) ... FAIL")
        sys.exit(1)

    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(len(sig), d=dt_sample)   # cycles per step
    k = 1 + int(np.argmax(spec[1:]))                  # skip DC
    # parabolic interpolation around the peak bin
    if 1 <= k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1]), np.log(spec[k]), np.log(spec[k + 1])
        shift = 0.5 * (a - c) / (a - 2 * b + c)
    else:
        shift = 0.0
    f_shed = (k + shift) * (freqs[1] - freqs[0])

    st = f_shed * d / u_in
    st_ref = 0.2665 - 1.0175 / np.sqrt(re)
    dev = abs(st - st_ref) / st_ref
    ok = dev < 0.15
    print(f"shedding frequency: {f_shed:.6e} cycles/step "
          f"(period {1.0 / f_shed:.0f} steps)")
    print(f"St = {st:.4f} vs Fey et al. (1998) unbounded St_ref = "
          f"{st_ref:.4f} at Re={re:.0f} (deviation {dev:.1%}) "
          f"... {'PASS' if ok else 'FAIL'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t_tail, sig / u_in, lw=0.8)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("uy / U at probe 0")
    axes[0].set_title("wake transverse velocity")
    axes[1].plot(freqs[1:] * d / u_in, spec[1:] / spec.max(), lw=0.8)
    axes[1].axvline(st_ref, color="tab:red", ls="--", lw=0.8,
                    label=f"St_ref={st_ref:.3f}")
    axes[1].axvline(st, color="tab:green", ls=":", lw=1.2,
                    label=f"St={st:.3f}")
    axes[1].set_xlim(0, 0.5)
    axes[1].set_xlabel("f D / U")
    axes[1].set_ylabel("normalized spectrum")
    axes[1].set_title("shedding spectrum")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Cylinder wake, Re={re:.0f}, D={d:.0f}")
    fig.tight_layout()
    figpath = run / "strouhal.png"
    fig.savefig(figpath, dpi=150)
    print(f"figure written: {figpath}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
