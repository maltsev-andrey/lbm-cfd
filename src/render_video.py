#!/usr/bin/env python3
"""
render_video.py - phase 5: hero video from the solver's frame dumps.

Reads <run>/frames/uxuy_*.bin (float32 ux+uy written by lbm_solver),
computes the vorticity field, renders matplotlib frames and encodes an
H.264 mp4 with the static ffmpeg from the imageio-ffmpeg wheel (same
pipeline as the leman-tsunami hero video). Optionally also a README GIF.

Visual: normalized vorticity w* = (dv/dx - du/dy) * D / U on a diverging
colormap, cylinder drawn from the solid mask, time stamp in convective
units t* = t U / D. Color limits are fixed from the late frames so the
scale does not pump.

Usage:
  python render_video.py <run_dir> [--fps 25] [--field vorticity|speed]
                         [--gif] [--gif-stride 2] [--keep-frames]
Output: <run>/vortex_<field>.mp4 (and .gif), frames_png/ is temporary.

Requires: numpy, matplotlib, imageio-ffmpeg (pip).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors


def read_params(path):
    p = {}
    for line in open(path):
        tok = line.split()
        if not tok or tok[0] == "probe":
            continue
        p[tok[0]] = float(tok[1])
    return p


def load_frame(path, ny, nx):
    buf = np.fromfile(path, dtype=np.float32)
    ux = buf[:ny * nx].reshape(ny, nx)
    uy = buf[ny * nx:].reshape(ny, nx)
    return ux, uy


def field_of(ux, uy, solid, which, d, u_in):
    if which == "vorticity":
        w = np.gradient(uy.astype(np.float64), axis=1) \
            - np.gradient(ux.astype(np.float64), axis=0)
        w = w * d / u_in
    else:
        w = np.sqrt(ux.astype(np.float64) ** 2 + uy ** 2) / u_in
    return np.ma.masked_where(solid, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--field", choices=["vorticity", "speed"],
                    default="vorticity")
    ap.add_argument("--gif", action="store_true",
                    help="also write a reduced GIF for the README")
    ap.add_argument("--gif-stride", type=int, default=2)
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    run = Path(args.run_dir)
    p = read_params(run / "params.txt")
    meta = read_params(run / "meta.txt")
    nx, ny = int(p["nx"]), int(p["ny"])
    d, u_in = meta["d"], meta["u_in"]
    re = meta["re"]
    solid = np.fromfile(run / "solid.bin",
                        dtype=np.uint8).reshape(ny, nx).astype(bool)

    frames = sorted((run / "frames").glob("uxuy_*.bin"))
    if not frames:
        print(f"no frames in {run}/frames")
        sys.exit(2)
    print(f"{len(frames)} frames, grid {nx}x{ny}, field {args.field}")

    # fixed color limits from the last quarter of the record
    sample = frames[int(0.75 * len(frames)):]
    vals = []
    for fp in sample[:: max(1, len(sample) // 8)]:
        ux, uy = load_frame(fp, ny, nx)
        vals.append(np.percentile(
            np.abs(field_of(ux, uy, solid, args.field, d, u_in).compressed()),
            99.5))
    lim = float(np.median(vals))
    if args.field == "vorticity":
        norm = colors.Normalize(vmin=-lim, vmax=lim)
        cmap = plt.get_cmap("RdBu_r").copy()
    else:
        norm = colors.Normalize(vmin=0.0, vmax=lim)
        cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#404040")                     # cylinder color
    print(f"color limit: {lim:.2f}")

    tmp = run / "frames_png"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()

    fig_w = 12.0
    fig_h = fig_w * ny / nx + 0.55
    for k, fp in enumerate(frames):
        step = int(fp.stem.split("_")[1])
        ux, uy = load_frame(fp, ny, nx)
        w = field_of(ux, uy, solid, args.field, d, u_in)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.imshow(w, origin="lower", cmap=cmap, norm=norm,
                  interpolation="bilinear")
        ax.set_axis_off()
        label = ("normalized vorticity" if args.field == "vorticity"
                 else "speed / U")
        ax.set_title(f"Karman vortex street  -  Re = {re:.0f}  -  "
                     f"t* = {step * u_in / d:6.1f}  -  {label}",
                     fontsize=11, loc="left")
        fig.tight_layout(pad=0.3)
        fig.savefig(tmp / f"f_{k:04d}.png", dpi=150)
        plt.close(fig)
        if (k + 1) % 50 == 0:
            print(f"  rendered {k + 1}/{len(frames)}")

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    except ImportError:
        ffmpeg = "ffmpeg"
        print("imageio-ffmpeg not installed, trying system ffmpeg")

    out = run / f"vortex_{args.field}.mp4"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error",
                    "-framerate", str(args.fps),
                    "-i", str(tmp / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-crf", "18", str(out)], check=True)
    print(f"video written: {out}")

    if args.gif:
        gif = run / f"vortex_{args.field}.gif"
        filt = (f"select=not(mod(n\\,{args.gif_stride})),"
                f"setpts=N/({args.fps}/{args.gif_stride})/TB,"
                f"scale=900:-1:flags=lanczos,"
                f"split[s0][s1];[s0]palettegen=max_colors=96[pal];"
                f"[s1][pal]paletteuse=dither=bayer")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error",
                        "-framerate", str(args.fps),
                        "-i", str(tmp / "f_%04d.png"),
                        "-vf", filt, str(gif)], check=True)
        print(f"gif written: {gif} "
              f"({gif.stat().st_size / 1e6:.1f} MB)")

    if not args.keep_frames:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
