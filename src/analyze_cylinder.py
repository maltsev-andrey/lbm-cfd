#!/usr/bin/env python3
"""
analyze_cylinder.py - phase 4: Strouhal number from the wake probes.

Reads <run>/probes.csv and <run>/meta.txt, takes the transverse
velocity uy at probe 0 (wake centerline, x = xc + 3D), discards the
first 40% of the record as transient, and measures the shedding
frequency two ways:

  St_fft - peak of the Hann-windowed FFT with parabolic interpolation
           around the peak bin (used for the spectrum figure);
  St     - mean period between linearly interpolated upward zero
           crossings of the detrended signal. On this clean
           single-frequency signal the crossing estimator resolves
           ~0.1%, well beyond the FFT bin width, and is therefore the
           reported value (and the one used by the verification
           grid-convergence study).

Reference: the Fey-Koenig-Eckelmann (1998) correlation for an
unbounded circular cylinder in the laminar shedding regime
(47 < Re < 180):  St(Re) = 0.2665 - 1.0175 / sqrt(Re)
At Re=100 this gives St = 0.1648. Our setup differs (periodic domain
of height 16 D, staircase cylinder, Ma = U/cs), so acceptance is
|St - St_ref| / St_ref < 15%, with the exact numbers reported.

measure_st() is importable (used by verification.py).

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


def st_reference(re):
    """Fey-Koenig-Eckelmann (1998), unbounded cylinder, 47 < Re < 180."""
    return 0.2665 - 1.0175 / np.sqrt(re)


def measure_st(run_dir, probe=0, drop=0.4):
    """Strouhal measurement from the wake probe. Returns a dict."""
    run = Path(run_dir)
    meta = read_meta(run / "meta.txt")
    d, u_in = meta["d"], meta["u_in"]

    data = np.genfromtxt(run / "probes.csv", delimiter=",", names=True)
    steps = data["step"]
    uy = data[f"uy{probe}"]
    dt_sample = steps[1] - steps[0]

    if not np.isfinite(uy).all():
        raise RuntimeError(f"{run}: probe signal contains NaN/inf - "
                           f"the run diverged (tau too close to 0.5 "
                           f"for this geometry?)")
    i0 = int(drop * len(uy))
    sig = uy[i0:] - uy[i0:].mean()
    t_tail = steps[i0:]
    amp = sig.std()
    res = {"meta": meta, "steps": t_tail, "signal": sig,
           "amp": amp, "amp_rel": amp / u_in,
           "st_ref": st_reference(meta["re"]),
           "st_fft": None, "st": None, "n_periods": 0,
           "freqs": None, "spec": None}
    if amp < 1e-3 * u_in:
        return res

    # FFT estimate (for the spectrum figure)
    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(len(sig), d=dt_sample)
    k = 1 + int(np.argmax(spec[1:]))
    if 1 <= k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1]), np.log(spec[k]), np.log(spec[k + 1])
        shift = 0.5 * (a - c) / (a - 2 * b + c)
    else:
        shift = 0.0
    f_fft = (k + shift) * (freqs[1] - freqs[0])
    res["freqs"], res["spec"] = freqs, spec
    res["st_fft"] = f_fft * d / u_in

    # zero-crossing estimate (the reported value)
    s = sig / amp
    idx = np.where((s[:-1] < 0.0) & (s[1:] >= 0.0))[0]
    t_cross = []
    for i in idx:
        frac = -s[i] / (s[i + 1] - s[i])
        t_cross.append(t_tail[i] + frac * dt_sample)
    t_cross = np.asarray(t_cross)
    if len(t_cross) >= 3:
        periods = np.diff(t_cross)
        # guard against double counting on noisy samples near zero
        periods = periods[periods > 0.5 * np.median(periods)]
        f_zc = 1.0 / periods.mean()
        res["st"] = f_zc * d / u_in
        res["n_periods"] = len(periods)
        res["st_std"] = periods.std() / periods.mean() * res["st"]
    return res


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_cylinder.py <run_dir>")
        sys.exit(2)
    run = Path(sys.argv[1])
    r = measure_st(run)
    meta = r["meta"]
    d, u_in, re = meta["d"], meta["u_in"], meta["re"]

    print(f"probe 0 uy: {len(r['signal'])} samples in analysis window, "
          f"std={r['amp']:.3e} ({r['amp_rel']:.1%} of U)")
    if r["st"] is None:
        print("no shedding detected (amplitude below 0.1% of U) ... FAIL")
        sys.exit(1)

    st, st_ref = r["st"], r["st_ref"]
    dev = abs(st - st_ref) / st_ref
    ok = dev < 0.15
    print(f"St (zero-crossing, {r['n_periods']} periods) = {st:.4f} "
          f"+- {r['st_std']:.4f}")
    print(f"St (FFT peak) = {r['st_fft']:.4f}")
    print(f"vs Fey et al. (1998) unbounded St_ref = {st_ref:.4f} at "
          f"Re={re:.0f} (deviation {dev:.1%}) ... {'PASS' if ok else 'FAIL'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(r["steps"], r["signal"] / u_in, lw=0.8)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("uy / U at probe 0")
    axes[0].set_title("wake transverse velocity")
    axes[1].plot(r["freqs"][1:] * d / u_in, r["spec"][1:] / r["spec"].max(),
                 lw=0.8)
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
