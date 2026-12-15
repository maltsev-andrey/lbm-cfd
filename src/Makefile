# lbm-cfd: solver builds
#
# lbm_solver          GPU, fp64, fmad disabled (bit-identity contract;
#                     both kernel variants: split and fused)
# lbm_solver_fp32     GPU, fp32, fmad enabled (performance build;
#                     verified against the fp64 reference by tolerance)
# lbm_solver_cpu      serial C++ fp64 build of the same source
# lbm_solver_cpu_fp32 serial C++ fp32 build
#
# sm_60 = Tesla P100, sm_70 = Tesla V100 (system CUDA 12.4, driver 550)

NVCC ?= nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70

all: lbm_solver

gpu: lbm_solver lbm_solver_fp32

lbm_solver: solver.cu
	$(NVCC) -O3 -fmad=false $(ARCH) -o $@ $<

lbm_solver_fp32: solver.cu
	$(NVCC) -O3 -DUSE_FP32 $(ARCH) -o $@ $<

lbm_solver_cpu: solver.cu
	$(CXX) -O2 -x c++ -ffp-contract=off -o $@ $<

lbm_solver_cpu_fp32: solver.cu
	$(CXX) -O2 -x c++ -DUSE_FP32 -o $@ $<

clean:
	rm -f lbm_solver lbm_solver_fp32 lbm_solver_cpu lbm_solver_cpu_fp32

.PHONY: all gpu clean
