# 1. SDK runtime recovery

**Local outcome | blocked before PathSolver.** The development container and the GPU host are distinct runtime namespaces. The local kernel exposes PCI metadata for four L40s and NVIDIA driver 580.178.04. The container has no NVIDIA device nodes. `nvidia-smi -L` returned 9 and the CUDA driver entry point `cuInit(0)` returned 304, `CUDA_ERROR_OPERATING_SYSTEM`. The presence of the OptiX shared object gives no execution evidence. The local venv has Python 3.11.18, Sionna RT 2.2.0, Mitsuba 3.9.1 and Dr.Jit 1.5.0. System LLVM remains 12. This round did not retry failed package downloads.

No Slurm/PBS command, Docker/Podman socket or corresponding authorized host execution connector was available in this session. The existing platform launch tooling supervises a local worker under its own GPU authorization and requires a mapped device. The local SSH executable alone does not identify an authorized execution destination. No host settings, credentials or existing GPU authorizations were changed. The final local worker attempt exited 2 and committed zero native samples. See `artifacts/neural_sim_v3/smoke-local-verified/{runtime,run}.json`.

## Minimal host command

Use the checkout that contains this module and the existing Python 3.11 runtime. Run inside a GPU allocation granted by the host or scheduler. Replace the selection below with the allocation's valid index or UUID. If the scheduler has already set a single valid `CUDA_VISIBLE_DEVICES`, retain it. The command defaults to `.venv-full/bin/python`. Export `WIWO_NWT_PYTHON` to use a different installed Python or `WIWO_OPTIX_LIBRARY` when the target host requires an explicit OptiX library path.

```bash
cd /root/project/WiWo-MA
export CUDA_VISIBLE_DEVICES=GPU_UUID
scripts/research/nwt_native_worker smoke artifacts/neural_sim_v3/smoke-gpu 180
```

The first run loads the repository reflector asset and a generated single ground slab. It requests two dual-polarized, single-spatial-link states. The worker checks device admission before importing the SDK, selects the CUDA variant explicitly, and passes only after two native solves, a nonzero response, CIR-to-CFR reconstruction and small-scene analytical consistency. It retains all valid per-port terms including zero cross-polarization coefficients. `timeout` sends TERM at the supplied limit and escalates after five seconds. The requested times in these examples are ceilings for a manually authorized smoke run. They do not estimate actual SDK cost.

Each completed frame saves `channel.npz`, complete raw and tabulated SDK path archives, state, config and hashes. `run.json` gives the status, source hashes and elapsed time. `runtime.json` identifies the backend environment, and `completed-states.json` preserves completed frames if a later solve fails. Native results also report Dr.Jit allocator peak, scene initialization and per-query timing. The spectral coefficients are unnormalized and reported with their baseband frequency offsets.

If the GPU checkout is separate, transfer the V3 source directory and worker script privately into a copy of **this same checkout** with the pinned platform code and assets. After the run, return only the output directory through the existing private workspace transfer. For example, create `tar -czf /tmp/nwt-smoke-gpu.tar.gz -C artifacts/neural_sim_v3 smoke-gpu` on that host and extract under the local `artifacts/neural_sim_v3/`. The smoke scene does not require the external Town02 pack. The city stage requires it on the GPU checkout and a fresh local preflight because the derived XML contains host-local mesh paths. No artifact upload is performed by the worker.

## Follow-up commands after successful smoke

Keep the same source and device assignment. Run the materials preflight on the same checkout before the city solve. Adjust the proposed ceilings to the resource owner's actual allocation.

```bash
.venv-full/bin/python -m wiwo_ma.neural_sim_v3 preflight \
  --out artifacts/neural_sim_v3/town-assets
scripts/research/nwt_native_worker town artifacts/neural_sim_v3/town-gpu 300 \
  --native-input artifacts/neural_sim_v3/smoke-gpu
scripts/research/nwt_native_worker ma artifacts/neural_sim_v3/ma-gpu 180 \
  --native-input artifacts/neural_sim_v3/smoke-gpu
.venv-full/bin/python -m wiwo_ma.neural_sim_v3 analyze \
  --native-input artifacts/neural_sim_v3/ma-gpu --out artifacts/neural_sim_v3/analysis-import
```
