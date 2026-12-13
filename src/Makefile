# lbm-cfd phase 3: CUDA solver build
#
# lbm_solver      GPU binary, fp64, fmad disabled (bit-identity contract)
# lbm_solver_cpu  serial C++ build of the same source, for checks without a GPU
#
# sm_60 = Tesla P100, sm_70 = Tesla V100 (system CUDA 12.4, driver 550)

NVCC ?= nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70

all: lbm_solver

lbm_solver: solver.cu
	$(NVCC) -O3 -fmad=false $(ARCH) -o $@ $<

lbm_solver_cpu: solver.cu
	$(CXX) -O2 -x c++ -ffp-contract=off -o $@ $<

clean:
	rm -f lbm_solver lbm_solver_cpu

.PHONY: all clean
