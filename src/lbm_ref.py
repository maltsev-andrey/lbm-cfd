#!/usr/bin/env python3
"""
lbm_ref.py - CPU reference solver: D2Q9 lattice Boltzmann, BGK collision.

Project: lbm-cfd (phase 1). Ground truth for the CUDA port (solver.cu),
same contract as swe_ref.py in leman-tsunami: the GPU build must be
bit-identical to this solver (fp64, fmad=false) on the full test suite.

Design choices made for a clean 1:1 CUDA port:
  - fp64 everywhere, purely local update (no reductions in the time step)
  - fixed accumulation order in macroscopic sums (f[0] + f[1] + ... + f[8])
  - step ordering: collide (fluid nodes) -> stream -> bounce-back (solid)
  - full-way bounce-back at solid nodes; moving walls via Ladd momentum
    correction: f_opp(x_s) = f_i(x_s) - 6 w_i rho0 (c_i . u_w)
  - body force via Guo et al. (2002) forcing:
      u      = (sum_i c_i f_i + F/2) / rho
      F_i    = w_i (1 - 1/(2 tau)) * [ 3 (c_i - u) . F + 9 (c_i . u)(c_i . F) ]
      f_i*   = f_i - (f_i - f_i^eq)/tau + F_i

Units: lattice units (dx = dt = 1), cs^2 = 1/3, nu = cs^2 (tau - 1/2).
Array layout: f[9, ny, nx], index [i, y, x].

D2Q9 ordering:
      6  2  5
      3  0  1
      7  4  8

Validation suite (run: python3 lbm_ref.py):
  T1 uniform equilibrium is stationary          (machine precision)
  T2 Taylor-Green vortex decay                  (nu_eff vs nominal, < 1%)
  T3 body-force Poiseuille channel              (vs analytic parabola, < 1%)
  T4 Couette flow, moving top wall              (vs linear profile, < 1%)
Every test also checks mass conservation (< 1e-12 relative drift).
"""

import sys
import time

import numpy as np

# ---------------------------------------------------------------- D2Q9 model

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4.0 / 9.0,
              1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
              1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0], dtype=np.float64)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2 = 1.0 / 3.0


def equilibrium(rho, ux, uy):
    """Second-order equilibrium distribution, feq[9, ny, nx]."""
    feq = np.empty((9,) + rho.shape, dtype=np.float64)
    usq = 1.5 * (ux * ux + uy * uy)
    for i in range(9):
        cu = 3.0 * (CX[i] * ux + CY[i] * uy)
        feq[i] = W[i] * rho * (1.0 + cu + 0.5 * cu * cu - usq)
    return feq


class LBM2D:
    """D2Q9 BGK solver on a periodic box with optional solid mask."""

    def __init__(self, nx, ny, tau, solid=None, force=(0.0, 0.0),
                 wall_ux=None, wall_uy=None, rho0=1.0,
                 bc_x="periodic", u_in=0.0):
        self.nx, self.ny = nx, ny
        self.bc_x = bc_x                 # "periodic" | "io" (Zou/He inlet
        self.u_in = float(u_in)          #  at x=0, outflow at x=nx-1)
        self.tau = float(tau)
        self.nu = CS2 * (self.tau - 0.5)
        self.gx, self.gy = float(force[0]), float(force[1])
        self.rho0 = float(rho0)
        shape = (ny, nx)
        self.solid = np.zeros(shape, dtype=bool) if solid is None else solid.astype(bool)
        self.fluid = ~self.solid
        self.wall_ux = np.zeros(shape) if wall_ux is None else wall_ux.astype(np.float64)
        self.wall_uy = np.zeros(shape) if wall_uy is None else wall_uy.astype(np.float64)
        self.f = equilibrium(np.full(shape, rho0, dtype=np.float64),
                             np.zeros(shape), np.zeros(shape))
        self.steps = 0

    # -- state -------------------------------------------------------------

    def init_state(self, rho, ux, uy):
        """Initialize populations at equilibrium for given macroscopic fields."""
        self.f = equilibrium(np.asarray(rho, dtype=np.float64),
                             np.asarray(ux, dtype=np.float64),
                             np.asarray(uy, dtype=np.float64))
        self.steps = 0

    def macroscopic(self):
        """Density and force-corrected velocity. Fixed accumulation order."""
        f = self.f
        rho = f[0].copy()
        for i in range(1, 9):
            rho = rho + f[i]
        jx = np.zeros_like(rho)
        jy = np.zeros_like(rho)
        for i in range(9):
            jx = jx + CX[i] * f[i]
            jy = jy + CY[i] * f[i]
        ux = (jx + 0.5 * self.gx) / rho
        uy = (jy + 0.5 * self.gy) / rho
        return rho, ux, uy

    def mass(self):
        return float(self.f.sum())

    # -- update ------------------------------------------------------------

    def step(self):
        # 1. collision on fluid nodes (Guo forcing)
        rho, ux, uy = self.macroscopic()
        feq = equilibrium(rho, ux, uy)
        inv_tau = 1.0 / self.tau
        pref = 1.0 - 0.5 * inv_tau
        gx, gy = self.gx, self.gy
        fluid = self.fluid
        for i in range(9):
            cu = CX[i] * ux + CY[i] * uy
            Fi = W[i] * pref * (3.0 * ((CX[i] - ux) * gx + (CY[i] - uy) * gy)
                                + 9.0 * cu * (CX[i] * gx + CY[i] * gy))
            post = self.f[i] - (self.f[i] - feq[i]) * inv_tau + Fi
            self.f[i] = np.where(fluid, post, self.f[i])

        # 2. streaming fused with half-way bounce-back (pull form).
        #    For each node and direction i the source is x - c_i; if that
        #    source is solid, the incoming population is the node's own
        #    post-collision f_opp reflected at the wall half-link, with
        #    the Ladd moving-wall term using the wall velocity stored at
        #    the solid source node:
        #      f_i(x, t+1) = f*_opp(i)(x, t) + 6 w_i rho0 (c_i . u_w(src))
        #    The same rule is applied at every node (solid included) so
        #    the update stays branch-uniform for the CUDA bit-identity
        #    contract; populations stored at solid nodes never feed back
        #    into the fluid.
        fpost = self.f
        fnew = np.empty_like(fpost)
        fnew[0] = fpost[0]
        has_solid = self.solid.any()
        for i in range(1, 9):
            shifted = np.roll(fpost[i], shift=(CY[i], CX[i]), axis=(0, 1))
            if has_solid:
                src_solid = np.roll(self.solid, shift=(CY[i], CX[i]),
                                    axis=(0, 1))
                uwx_s = np.roll(self.wall_ux, shift=(CY[i], CX[i]),
                                axis=(0, 1))
                uwy_s = np.roll(self.wall_uy, shift=(CY[i], CX[i]),
                                axis=(0, 1))
                corr = 6.0 * W[i] * self.rho0 * (CX[i] * uwx_s
                                                 + CY[i] * uwy_s)
                fnew[i] = np.where(src_solid, fpost[OPP[i]] + corr,
                                   shifted)
            else:
                fnew[i] = shifted
        self.f = fnew

        # 4. open boundaries in x: Zou/He velocity inlet at x=0 (unknowns
        #    f1,f5,f8 reconstructed for u=(u_in,0)), first-order outflow
        #    at x=nx-1 (unknowns f3,f6,f7 copied from x=nx-2). y stays
        #    periodic. The streaming wrap-around in x only feeds the
        #    populations overwritten here, so periodic streaming is harmless.
        if self.bc_x == "io":
            f = self.f
            u = self.u_in
            f0, f2, f4 = f[0][:, 0], f[2][:, 0], f[4][:, 0]
            f3, f6, f7 = f[3][:, 0], f[6][:, 0], f[7][:, 0]
            rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - u)
            f[1][:, 0] = f3 + (2.0 / 3.0) * rho * u
            f[5][:, 0] = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u
            f[8][:, 0] = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u
            f[3][:, -1] = f[3][:, -2]
            f[6][:, -1] = f[6][:, -2]
            f[7][:, -1] = f[7][:, -2]

        self.steps += 1

    def run(self, nsteps):
        for _ in range(nsteps):
            self.step()


# ---------------------------------------------------------------- test utils

def _report(name, err, tol, extra=""):
    ok = err < tol
    status = "PASS" if ok else "FAIL"
    print(f"  {name}: err={err:.3e} tol={tol:.1e} {extra} ... {status}")
    return ok


def _mass_ok(m0, m1):
    drift = abs(m1 - m0) / m0
    return _report("mass conservation", drift, 1e-12)


# ---------------------------------------------------------------- T1 uniform

def test_uniform():
    print("T1 uniform equilibrium stays stationary")
    n = 32
    sim = LBM2D(n, n, tau=0.8)
    m0 = sim.mass()
    sim.run(200)
    _, ux, uy = sim.macroscopic()
    err = max(np.abs(ux).max(), np.abs(uy).max())
    ok = _report("max |u| after 200 steps", err, 1e-14)
    return ok and _mass_ok(m0, sim.mass())


# ----------------------------------------------------------- T2 Taylor-Green

def test_taylor_green():
    print("T2 Taylor-Green vortex decay (effective viscosity)")
    n = 64
    tau = 0.8
    nu = CS2 * (tau - 0.5)
    u0 = 0.04
    k = 2.0 * np.pi / n
    x = np.arange(n)
    X, Y = np.meshgrid(x, x)                      # shape (ny, nx)
    ux = -u0 * np.cos(k * X) * np.sin(k * Y)
    uy = u0 * np.sin(k * X) * np.cos(k * Y)
    rho = 1.0 - (3.0 * u0 * u0 / 4.0) * (np.cos(2 * k * X) + np.cos(2 * k * Y))

    sim = LBM2D(n, n, tau=tau)
    sim.init_state(rho, ux, uy)
    m0 = sim.mass()

    # kinetic energy decays as exp(-4 nu k^2 t); fit after a short transient
    t0, t1 = 200, 2200
    energy = []
    for t in range(t1 + 1):
        if t >= t0:
            _, vx, vy = sim.macroscopic()
            energy.append((vx * vx + vy * vy).sum())
        sim.step()
    tt = np.arange(t0, t1 + 1, dtype=np.float64)
    slope = np.polyfit(tt, np.log(np.asarray(energy)), 1)[0]
    nu_eff = -slope / (4.0 * k * k)
    err = abs(nu_eff - nu) / nu
    ok = _report("nu_eff vs nominal", err, 1e-2,
                 extra=f"(nu_eff={nu_eff:.6f}, nu={nu:.6f})")
    return ok and _mass_ok(m0, sim.mass())


# ------------------------------------------------------------- T3 Poiseuille

def test_poiseuille():
    print("T3 body-force Poiseuille channel vs analytic parabola")
    nx, nf = 8, 32                                 # nf fluid rows
    ny = nf + 2                                    # solid rows y=0, y=ny-1
    tau = 1.0
    nu = CS2 * (tau - 0.5)
    H = float(nf)                                  # walls at y=0.5, y=ny-1.5
    gx = 0.05 * 8.0 * nu / (H * H)                 # u_max ~ 0.05

    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = True
    solid[-1, :] = True
    sim = LBM2D(nx, ny, tau=tau, solid=solid, force=(gx, 0.0))
    m0 = sim.mass()

    sim.run(20000)
    _, ux, _ = sim.macroscopic()
    prof = ux[1:-1, 0]
    sim.run(200)                                   # steady-state check
    _, ux2, _ = sim.macroscopic()
    dsteady = np.abs(ux2[1:-1, 0] - prof).max()
    ok = _report("steady state", dsteady, 1e-10)

    y = np.arange(1, ny - 1, dtype=np.float64)
    ua = gx / (2.0 * nu) * (y - 0.5) * (ny - 1.5 - y)
    err = np.abs(prof - ua).max() / ua.max()
    ok = _report("profile vs analytic", err, 1e-2,
                 extra=f"(u_max={prof.max():.5f}, analytic={ua.max():.5f})") and ok
    return ok and _mass_ok(m0, sim.mass())


# ---------------------------------------------------------------- T4 Couette

def test_couette():
    print("T4 Couette flow, moving top wall vs linear profile")
    nx, nf = 8, 32
    ny = nf + 2
    tau = 1.0
    U = 0.05

    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = True
    solid[-1, :] = True
    wall_ux = np.zeros((ny, nx))
    wall_ux[-1, :] = U
    sim = LBM2D(nx, ny, tau=tau, solid=solid, wall_ux=wall_ux)
    m0 = sim.mass()

    sim.run(20000)
    _, ux, _ = sim.macroscopic()
    prof = ux[1:-1, 0]

    y = np.arange(1, ny - 1, dtype=np.float64)
    ua = U * (y - 0.5) / (ny - 2.0)                # 0 at y=0.5, U at y=ny-1.5
    err = np.abs(prof - ua).max() / U
    ok = _report("profile vs analytic", err, 1e-2,
                 extra=f"(u_top={prof[-1]:.5f}, analytic={ua[-1]:.5f})")
    return ok and _mass_ok(m0, sim.mass())


# --------------------------------------------------------------------- main

def main():
    t_start = time.time()
    results = [test_uniform(), test_taylor_green(),
               test_poiseuille(), test_couette()]
    n_pass = sum(results)
    print(f"{n_pass}/{len(results)} tests passed in {time.time() - t_start:.1f} s")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
