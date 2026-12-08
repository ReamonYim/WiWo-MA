# 1. SDK runtime and native calibration

**Status | Blocked before the first PathSolver call.** The developer shell is an Ubuntu 20.04 x86-64 container on a host whose kernel reports four NVIDIA L40 PCI devices and driver 580.178.04. This shell exposes zero `/dev/nvidia*` device nodes. `nvidia-smi -L` cannot communicate with the driver in this device namespace. CUDA driver and OptiX shared objects exist on disk. CUDA and OptiX execution remain unverified. Linux reports 104 CPUs in the process affinity mask, unrestricted cgroup CPU bandwidth, and an 8 GiB memory cap. Benchmarks use one BLAS thread.

| Component | Observed |
|---|---|
| Interpreter | `.venv-full/bin/python` 3.11.18, glibc 2.31 |
| Python packages | Sionna RT 2.2.0, Mitsuba 3.9.1, Dr.Jit 1.5.0 |
| LLVM | System LLVM 12, base Conda LLVM 10, initial `DRJIT_LIBLLVM_PATH` unset |
| CPU attempt | Mitsuba LLVM variant initialization fails. The explicit LLVM 12 attempt exposes Dr.Jit’s minimum LLVM 15 requirement. |
| Independent LLVM 18 install | Conda fails reaching channel metadata with `ProxyError`. The frozen platform environment was untouched. |
| Native products | Zero accepted native CSI states and zero new GPU seconds |

Raw records are `artifacts/neural_sim_v2/runtime-audit.json`, `llvm-install.log`, `calibration.log` and `calibration.json`. The Ubuntu Focal metadata also lists a compatible LLVM 18 package. The independent HTTPS download failed to connect in this shell. A successful Python import or installed-package check does not establish PathSolver availability.

## Native gate

`native.py` defines the calibration and the experimental cost gate. Calibration checks pure LOS, direction and polarization channels, a finite dielectric slab, seed-repeat error, ±0.5 mm translation, ±0.05° rotation and a dual-polarized CIR/CFR phase check on unnormalized delays. Shared seeds isolate pose effects from stochastic discovery; alternate seeds measure discovery variance. The narrowest observed action effect must clear the repeat-error floor before the corpus is used to train an action-sensitive model. SDK agreement and the micro-motion noise floor are currently **Unknown**.

Use an independent compatible LLVM library with the existing Python packages. No root package changes are necessary. With network access, the following commands select the CPU backend explicitly.

```bash
conda create -y -p "$PWD/.envs/neural-v2-llvm" -c conda-forge libllvm18
find "$PWD/.envs/neural-v2-llvm/lib" -maxdepth 1 -name 'libLLVM*.so*'
export DRJIT_LIBLLVM_PATH=/absolute/path/to/the/installed/libLLVM.so
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-full/bin/python -m wiwo_ma.neural_sim_v2 calibrate
```

After reviewing the vehicle bindings and obtaining a passing gate, `city-native-gate --accept-unverified-vehicle-bindings` measures four reduced and six Full64 Town02 states. Review the recorded repeat statistics and actor material evidence before scaling. For the configured 40 UE × 1 RX × 64 TX × 64 tone output, complex64 CSI alone is 1.25 MiB per state before compression. A batch of 200–500 states would represent 250–625 MiB of raw CSI, plus masks and state records, and potentially much larger path exports. The CPU and GPU costs for a Full64 native state, peak GPU memory and native HDF5 output size are **Unknown**. A mapped GPU and a separately authorized budget are prerequisites for a GPU run.
