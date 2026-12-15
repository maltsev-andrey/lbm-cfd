/*
 * solver.cu - D2Q9 BGK lattice Boltzmann solver, CUDA port of lbm_ref.py.
 *
 * Project: lbm-cfd (phase 3 + phase 4 extensions). Bit-identity contract
 * (same as the leman-tsunami solver): built as fp64 with -fmad=false, this
 * binary reproduces lbm_ref.py exactly - max abs diff 0.0 on the full test
 * suite including the open-boundary cases (verified by compare_vs_ref.py).
 *
 * The file compiles two ways from the same source:
 *   nvcc -O3 -fmad=false ...           -> lbm_solver      (GPU, production)
 *   g++  -O2 -x c++ -ffp-contract=off  -> lbm_solver_cpu  (serial CPU check)
 * The cell-level functions are shared, so the CPU build runs the exact
 * same arithmetic; it exists to verify the port logic without a GPU.
 *
 * Update order per step, mirroring lbm_ref.py exactly:
 *   1. collide (fluid nodes only, Guo forcing)
 *   2. stream  (periodic pull: fdst[i](x) = fsrc[i](x - c_i))
 *   3. bounce-back at solid nodes (full-way, Ladd moving-wall term)
 *   4. if bc_x=1: Zou/He velocity inlet at x=0, outflow at x=nx-1
 *
 * Diagnostics (do not touch the state, excluded from the contract):
 *   - probes: every probe_every steps, (rho,ux,uy) at given points
 *     -> <run>/probes.csv
 *   - frames: every frame_every steps, ux+uy as float32 [2][ny][nx]
 *     -> <run>/frames/uxuy_<step>.bin
 *
 * Run directory layout (written by compare_vs_ref.py / prepare scripts):
 *   params.txt    key value lines:
 *                   nx ny tau gx gy rho0 nsteps        (required-ish)
 *                   bc_x (0 periodic | 1 io)  u_in
 *                   frame_every  probe_every
 *                   probe <x> <y>              (repeatable)
 *   f_in.bin      f[9][ny][nx], float64, C order
 *   solid.bin     uint8 [ny][nx], 1 = solid
 *   wall_ux.bin   float64 [ny][nx] wall velocity (used at solid nodes)
 *   wall_uy.bin   float64 [ny][nx]
 * Output:
 *   f_out.bin     f[9][ny][nx] after nsteps, plus probes.csv / frames/
 * stdout: "done steps=N wall=S.SSS mlups=M.MM"
 *
 * Usage: ./lbm_solver <run_dir>
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>

/* ------------------------------------------------------------ D2Q9 model */

#ifdef __CUDACC__
#define MODEL_CONST __constant__
#define FN __device__ __forceinline__
#else
#define MODEL_CONST static const
#define FN static inline
#endif

MODEL_CONST int c_cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
MODEL_CONST int c_cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
MODEL_CONST int c_opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
MODEL_CONST double c_w[9] = {4.0 / 9.0,
                             1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
                             1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};

/* ------------------------------------------------- shared cell functions */

/* Density and force-corrected velocity of one cell; accumulation order
 * matches lbm_ref.macroscopic() exactly. */
FN void cell_macro(const double fr[9], double gx, double gy,
                   double *rho_o, double *ux_o, double *uy_o)
{
    double rho = fr[0];
    for (int i = 1; i < 9; i++) rho = rho + fr[i];
    double jx = 0.0, jy = 0.0;
    for (int i = 0; i < 9; i++) {
        jx = jx + (double)c_cx[i] * fr[i];
        jy = jy + (double)c_cy[i] * fr[i];
    }
    *rho_o = rho;
    *ux_o = (jx + 0.5 * gx) / rho;
    *uy_o = (jy + 0.5 * gy) / rho;
}

/* BGK collision with Guo forcing on one fluid cell; fr[9] in registers. */
FN void cell_collide(double fr[9], double inv_tau, double pref,
                     double gx, double gy)
{
    double rho, ux, uy;
    cell_macro(fr, gx, gy, &rho, &ux, &uy);
    double usq = 1.5 * (ux * ux + uy * uy);
    for (int i = 0; i < 9; i++) {
        double cxd = (double)c_cx[i], cyd = (double)c_cy[i];
        double cu3 = 3.0 * (cxd * ux + cyd * uy);
        double feq = c_w[i] * rho * (1.0 + cu3 + 0.5 * cu3 * cu3 - usq);
        double cu = cxd * ux + cyd * uy;
        double Fi = c_w[i] * pref *
                    (3.0 * ((cxd - ux) * gx + (cyd - uy) * gy)
                     + 9.0 * cu * (cxd * gx + cyd * gy));
        fr[i] = fr[i] - (fr[i] - feq) * inv_tau + Fi;
    }
}

/* Full-way bounce-back with Ladd correction on one solid cell. */
FN void cell_bounce(double fr[9], double out[9], double wx, double wy,
                    double rho0)
{
    out[0] = fr[0];
    for (int i = 1; i < 9; i++) {
        double corr = 6.0 * c_w[i] * rho0
                      * ((double)c_cx[i] * wx + (double)c_cy[i] * wy);
        out[c_opp[i]] = fr[i] - corr;
    }
}

/* Zou/He inlet (x=0) and first-order outflow (x=nx-1) for one row y.
 * Expression order matches the bc_x == "io" block of lbm_ref.step(). */
FN void cell_bc_io(double *f, int nx, int ny, int y, double u_in)
{
    long n = (long)nx * ny;
    long i0 = (long)y * nx;                       /* inlet column */
    double f0 = f[0 * n + i0], f2 = f[2 * n + i0], f4 = f[4 * n + i0];
    double f3 = f[3 * n + i0], f6 = f[6 * n + i0], f7 = f[7 * n + i0];
    double rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - u_in);
    f[1 * n + i0] = f3 + (2.0 / 3.0) * rho * u_in;
    f[5 * n + i0] = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u_in;
    f[8 * n + i0] = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u_in;
    long io = (long)y * nx + (nx - 1);            /* outflow column */
    long is = (long)y * nx + (nx - 2);
    f[3 * n + io] = f[3 * n + is];
    f[6 * n + io] = f[6 * n + is];
    f[7 * n + io] = f[7 * n + is];
}

/* ------------------------------------------------------------ GPU kernels */

#ifdef __CUDACC__

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);         \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void k_collide(double *f, const unsigned char *solid,
                          int nx, int ny, double inv_tau, double pref,
                          double gx, double gy)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    long n = (long)nx * ny, idx = (long)y * nx + x;
    if (solid[idx]) return;
    double fr[9];
    for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
    cell_collide(fr, inv_tau, pref, gx, gy);
    for (int i = 0; i < 9; i++) f[i * n + idx] = fr[i];
}

__global__ void k_stream(const double *fsrc, double *fdst, int nx, int ny)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    long n = (long)nx * ny, idx = (long)y * nx + x;
    for (int i = 0; i < 9; i++) {
        int xs = x - c_cx[i];
        int ys = y - c_cy[i];
        if (xs < 0) xs += nx; else if (xs >= nx) xs -= nx;
        if (ys < 0) ys += ny; else if (ys >= ny) ys -= ny;
        fdst[i * n + idx] = fsrc[i * n + (long)ys * nx + xs];
    }
}

__global__ void k_bounce(double *f, const unsigned char *solid,
                         const double *uwx, const double *uwy,
                         int nx, int ny, double rho0)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    long n = (long)nx * ny, idx = (long)y * nx + x;
    if (!solid[idx]) return;
    double fr[9], out[9];
    for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
    cell_bounce(fr, out, uwx[idx], uwy[idx], rho0);
    for (int i = 0; i < 9; i++) f[i * n + idx] = out[i];
}

__global__ void k_bc_io(double *f, int nx, int ny, double u_in)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= ny) return;
    cell_bc_io(f, nx, ny, y, u_in);
}

__global__ void k_probe(const double *f, const long *pidx, int np,
                        long n, double gx, double gy, double *out)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    long idx = pidx[p];
    double fr[9];
    for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
    cell_macro(fr, gx, gy, &out[3 * p], &out[3 * p + 1], &out[3 * p + 2]);
}

__global__ void k_macro_f32(const double *f, int nx, int ny,
                            double gx, double gy, float *ux, float *uy)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    long n = (long)nx * ny, idx = (long)y * nx + x;
    double fr[9];
    for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
    double rho, u, v;
    cell_macro(fr, gx, gy, &rho, &u, &v);
    ux[idx] = (float)u;
    uy[idx] = (float)v;
}

#endif /* __CUDACC__ */

/* --------------------------------------------------------------- CPU path */

#ifndef __CUDACC__

static void cpu_collide(double *f, const unsigned char *solid,
                        int nx, int ny, double inv_tau, double pref,
                        double gx, double gy)
{
    long n = (long)nx * ny;
    for (long idx = 0; idx < n; idx++) {
        if (solid[idx]) continue;
        double fr[9];
        for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
        cell_collide(fr, inv_tau, pref, gx, gy);
        for (int i = 0; i < 9; i++) f[i * n + idx] = fr[i];
    }
}

static void cpu_stream(const double *fsrc, double *fdst, int nx, int ny)
{
    long n = (long)nx * ny;
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            long idx = (long)y * nx + x;
            for (int i = 0; i < 9; i++) {
                int xs = x - c_cx[i];
                int ys = y - c_cy[i];
                if (xs < 0) xs += nx; else if (xs >= nx) xs -= nx;
                if (ys < 0) ys += ny; else if (ys >= ny) ys -= ny;
                fdst[i * n + idx] = fsrc[i * n + (long)ys * nx + xs];
            }
        }
}

static void cpu_bounce(double *f, const unsigned char *solid,
                       const double *uwx, const double *uwy,
                       int nx, int ny, double rho0)
{
    long n = (long)nx * ny;
    for (long idx = 0; idx < n; idx++) {
        if (!solid[idx]) continue;
        double fr[9], out[9];
        for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
        cell_bounce(fr, out, uwx[idx], uwy[idx], rho0);
        for (int i = 0; i < 9; i++) f[i * n + idx] = out[i];
    }
}

static void cpu_bc_io(double *f, int nx, int ny, double u_in)
{
    for (int y = 0; y < ny; y++) cell_bc_io(f, nx, ny, y, u_in);
}

static void cpu_probe(const double *f, const std::vector<long> &pidx,
                      long n, double gx, double gy, double *out)
{
    for (size_t p = 0; p < pidx.size(); p++) {
        double fr[9];
        for (int i = 0; i < 9; i++) fr[i] = f[i * n + pidx[p]];
        cell_macro(fr, gx, gy, &out[3 * p], &out[3 * p + 1], &out[3 * p + 2]);
    }
}

static void cpu_macro_f32(const double *f, int nx, int ny,
                          double gx, double gy, float *ux, float *uy)
{
    long n = (long)nx * ny;
    for (long idx = 0; idx < n; idx++) {
        double fr[9];
        for (int i = 0; i < 9; i++) fr[i] = f[i * n + idx];
        double rho, u, v;
        cell_macro(fr, gx, gy, &rho, &u, &v);
        ux[idx] = (float)u;
        uy[idx] = (float)v;
    }
}

#endif /* !__CUDACC__ */

/* -------------------------------------------------------------------- I/O */

struct Params {
    int nx = 0, ny = 0, nsteps = 0;
    double tau = 0.0, gx = 0.0, gy = 0.0, rho0 = 1.0;
    int bc_x = 0;                /* 0 periodic, 1 io */
    double u_in = 0.0;
    int frame_every = 0;         /* 0 = off */
    int probe_every = 0;         /* 0 = off */
    std::vector<int> probe_x, probe_y;
};

static Params read_params(const std::string &path)
{
    FILE *fh = fopen(path.c_str(), "r");
    if (!fh) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    Params p;
    char key[64];
    while (fscanf(fh, "%63s", key) == 1) {
        if (!strcmp(key, "probe")) {
            int px, py;
            if (fscanf(fh, "%d %d", &px, &py) != 2) {
                fprintf(stderr, "bad probe line\n"); exit(1);
            }
            p.probe_x.push_back(px);
            p.probe_y.push_back(py);
            continue;
        }
        double val;
        if (fscanf(fh, "%lf", &val) != 1) {
            fprintf(stderr, "missing value for key %s\n", key); exit(1);
        }
        if (!strcmp(key, "nx")) p.nx = (int)val;
        else if (!strcmp(key, "ny")) p.ny = (int)val;
        else if (!strcmp(key, "nsteps")) p.nsteps = (int)val;
        else if (!strcmp(key, "tau")) p.tau = val;
        else if (!strcmp(key, "gx")) p.gx = val;
        else if (!strcmp(key, "gy")) p.gy = val;
        else if (!strcmp(key, "rho0")) p.rho0 = val;
        else if (!strcmp(key, "bc_x")) p.bc_x = (int)val;
        else if (!strcmp(key, "u_in")) p.u_in = val;
        else if (!strcmp(key, "frame_every")) p.frame_every = (int)val;
        else if (!strcmp(key, "probe_every")) p.probe_every = (int)val;
        else { fprintf(stderr, "unknown key %s\n", key); exit(1); }
    }
    fclose(fh);
    if (p.nx <= 0 || p.ny <= 0 || p.tau <= 0.5 || p.nsteps < 0) {
        fprintf(stderr, "bad params (nx=%d ny=%d tau=%g nsteps=%d)\n",
                p.nx, p.ny, p.tau, p.nsteps);
        exit(1);
    }
    for (size_t i = 0; i < p.probe_x.size(); i++)
        if (p.probe_x[i] < 0 || p.probe_x[i] >= p.nx ||
            p.probe_y[i] < 0 || p.probe_y[i] >= p.ny) {
            fprintf(stderr, "probe %zu out of domain\n", i);
            exit(1);
        }
    return p;
}

static void read_bin(const std::string &path, void *buf, size_t bytes)
{
    FILE *fh = fopen(path.c_str(), "rb");
    if (!fh) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    if (fread(buf, 1, bytes, fh) != bytes) {
        fprintf(stderr, "short read on %s\n", path.c_str());
        exit(1);
    }
    fclose(fh);
}

static void write_bin(const std::string &path, const void *buf, size_t bytes)
{
    FILE *fh = fopen(path.c_str(), "wb");
    if (!fh) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    if (fwrite(buf, 1, bytes, fh) != bytes) {
        fprintf(stderr, "short write on %s\n", path.c_str());
        exit(1);
    }
    fclose(fh);
}

static void write_frame(const std::string &dir, int step,
                        const float *ux, const float *uy, long n)
{
    char name[64];
    snprintf(name, sizeof(name), "/frames/uxuy_%08d.bin", step);
    FILE *fh = fopen((dir + name).c_str(), "wb");
    if (!fh) { fprintf(stderr, "cannot open frame %s\n", name); exit(1); }
    fwrite(ux, sizeof(float), n, fh);
    fwrite(uy, sizeof(float), n, fh);
    fclose(fh);
}

static void write_probes_csv(const std::string &dir, const Params &p,
                             const std::vector<int> &steps,
                             const std::vector<double> &rows)
{
    FILE *fh = fopen((dir + "/probes.csv").c_str(), "w");
    if (!fh) { fprintf(stderr, "cannot open probes.csv\n"); exit(1); }
    fprintf(fh, "step");
    for (size_t i = 0; i < p.probe_x.size(); i++)
        fprintf(fh, ",rho%zu,ux%zu,uy%zu", i, i, i);
    fprintf(fh, "\n");
    size_t ncol = 3 * p.probe_x.size();
    for (size_t r = 0; r < steps.size(); r++) {
        fprintf(fh, "%d", steps[r]);
        for (size_t c = 0; c < ncol; c++)
            fprintf(fh, ",%.17g", rows[r * ncol + c]);
        fprintf(fh, "\n");
    }
    fclose(fh);
}

/* ------------------------------------------------------------------- main */

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <run_dir>\n", argv[0]);
        return 1;
    }
    std::string dir(argv[1]);
    Params p = read_params(dir + "/params.txt");
    long n = (long)p.nx * p.ny;
    size_t fbytes = 9 * (size_t)n * sizeof(double);
    int np = (int)p.probe_x.size();

    double *h_f = (double *)malloc(fbytes);
    unsigned char *h_solid = (unsigned char *)malloc(n);
    double *h_uwx = (double *)malloc(n * sizeof(double));
    double *h_uwy = (double *)malloc(n * sizeof(double));
    read_bin(dir + "/f_in.bin", h_f, fbytes);
    read_bin(dir + "/solid.bin", h_solid, n);
    read_bin(dir + "/wall_ux.bin", h_uwx, n * sizeof(double));
    read_bin(dir + "/wall_uy.bin", h_uwy, n * sizeof(double));

    std::vector<long> probe_idx;
    for (int i = 0; i < np; i++)
        probe_idx.push_back((long)p.probe_y[i] * p.nx + p.probe_x[i]);
    std::vector<int> probe_steps;
    std::vector<double> probe_rows;
    std::vector<double> probe_buf(3 * (np ? np : 1));

    float *h_uxf = NULL, *h_uyf = NULL;
    if (p.frame_every > 0) {
        mkdir((dir + "/frames").c_str(), 0775);
        h_uxf = (float *)malloc(n * sizeof(float));
        h_uyf = (float *)malloc(n * sizeof(float));
    }

    double inv_tau = 1.0 / p.tau;
    double pref = 1.0 - 0.5 * inv_tau;

    auto t0 = std::chrono::steady_clock::now();

#ifdef __CUDACC__
    double *d_f, *d_tmp, *d_uwx, *d_uwy, *d_probe = NULL;
    long *d_pidx = NULL;
    float *d_uxf = NULL, *d_uyf = NULL;
    unsigned char *d_solid;
    CUDA_CHECK(cudaMalloc(&d_f, fbytes));
    CUDA_CHECK(cudaMalloc(&d_tmp, fbytes));
    CUDA_CHECK(cudaMalloc(&d_solid, n));
    CUDA_CHECK(cudaMalloc(&d_uwx, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_uwy, n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_f, h_f, fbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_solid, h_solid, n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uwx, h_uwx, n * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uwy, h_uwy, n * sizeof(double),
                          cudaMemcpyHostToDevice));
    if (np) {
        CUDA_CHECK(cudaMalloc(&d_pidx, np * sizeof(long)));
        CUDA_CHECK(cudaMalloc(&d_probe, 3 * np * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_pidx, probe_idx.data(), np * sizeof(long),
                              cudaMemcpyHostToDevice));
    }
    if (p.frame_every > 0) {
        CUDA_CHECK(cudaMalloc(&d_uxf, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_uyf, n * sizeof(float)));
    }

    dim3 block(32, 8);
    dim3 grid((p.nx + block.x - 1) / block.x, (p.ny + block.y - 1) / block.y);

    for (int s = 0; s < p.nsteps; s++) {
        k_collide<<<grid, block>>>(d_f, d_solid, p.nx, p.ny,
                                   inv_tau, pref, p.gx, p.gy);
        k_stream<<<grid, block>>>(d_f, d_tmp, p.nx, p.ny);
        double *swap = d_f; d_f = d_tmp; d_tmp = swap;
        k_bounce<<<grid, block>>>(d_f, d_solid, d_uwx, d_uwy,
                                  p.nx, p.ny, p.rho0);
        if (p.bc_x == 1)
            k_bc_io<<<(p.ny + 127) / 128, 128>>>(d_f, p.nx, p.ny, p.u_in);

        int step1 = s + 1;
        if (np && p.probe_every > 0 && step1 % p.probe_every == 0) {
            k_probe<<<(np + 31) / 32, 32>>>(d_f, d_pidx, np, n,
                                            p.gx, p.gy, d_probe);
            CUDA_CHECK(cudaMemcpy(probe_buf.data(), d_probe,
                                  3 * np * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            probe_steps.push_back(step1);
            probe_rows.insert(probe_rows.end(), probe_buf.begin(),
                              probe_buf.begin() + 3 * np);
        }
        if (p.frame_every > 0 && step1 % p.frame_every == 0) {
            k_macro_f32<<<grid, block>>>(d_f, p.nx, p.ny, p.gx, p.gy,
                                         d_uxf, d_uyf);
            CUDA_CHECK(cudaMemcpy(h_uxf, d_uxf, n * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_uyf, d_uyf, n * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            write_frame(dir, step1, h_uxf, h_uyf, n);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_f, d_f, fbytes, cudaMemcpyDeviceToHost));
    cudaFree(d_f); cudaFree(d_tmp); cudaFree(d_solid);
    cudaFree(d_uwx); cudaFree(d_uwy);
    if (d_pidx) cudaFree(d_pidx);
    if (d_probe) cudaFree(d_probe);
    if (d_uxf) cudaFree(d_uxf);
    if (d_uyf) cudaFree(d_uyf);
#else
    double *h_tmp = (double *)malloc(fbytes);
    for (int s = 0; s < p.nsteps; s++) {
        cpu_collide(h_f, h_solid, p.nx, p.ny, inv_tau, pref, p.gx, p.gy);
        cpu_stream(h_f, h_tmp, p.nx, p.ny);
        double *swap = h_f; h_f = h_tmp; h_tmp = swap;
        cpu_bounce(h_f, h_solid, h_uwx, h_uwy, p.nx, p.ny, p.rho0);
        if (p.bc_x == 1)
            cpu_bc_io(h_f, p.nx, p.ny, p.u_in);

        int step1 = s + 1;
        if (np && p.probe_every > 0 && step1 % p.probe_every == 0) {
            cpu_probe(h_f, probe_idx, n, p.gx, p.gy, probe_buf.data());
            probe_steps.push_back(step1);
            probe_rows.insert(probe_rows.end(), probe_buf.begin(),
                              probe_buf.begin() + 3 * np);
        }
        if (p.frame_every > 0 && step1 % p.frame_every == 0) {
            cpu_macro_f32(h_f, p.nx, p.ny, p.gx, p.gy, h_uxf, h_uyf);
            write_frame(dir, step1, h_uxf, h_uyf, n);
        }
    }
    free(h_tmp);
#endif

    auto t1 = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();
    double mlups = wall > 0.0 ? (double)n * p.nsteps / wall / 1e6 : 0.0;

    write_bin(dir + "/f_out.bin", h_f, fbytes);
    if (np && p.probe_every > 0)
        write_probes_csv(dir, p, probe_steps, probe_rows);
    printf("done steps=%d wall=%.3f mlups=%.2f\n", p.nsteps, wall, mlups);

    free(h_f); free(h_solid); free(h_uwx); free(h_uwy);
    if (h_uxf) free(h_uxf);
    if (h_uyf) free(h_uyf);
    return 0;
}
