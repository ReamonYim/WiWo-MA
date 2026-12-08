# Native CUDA study | verified smoke and staged experiment

This report uses the original CUDA outputs in `artifacts/neural_sim_v3/smoke-gpu`. The GPU shell and the Codex execution namespace share artifacts. Only the user shell has mapped NVIDIA devices. No installed environment, original worker, smoke receipt, V1 or V2 source or dataset was changed.

## Native calibration

The source manifest matches all 22 current files. The committed index has exactly two unique rows and agrees with the per-frame receipts. The channel, complete path table, config and physical state file hashes match. The receipts identify Sionna RT 2.2.0, Mitsuba 3.9.1, Dr.Jit 1.5.0, CUDA device selection 0 on an L40, and `cuda_ad_mono_polarized`.

Both channels are finite unnormalized complex64 with axes `[UE, RX, TX, tone] = [1,2,2,16]`. Each has one actual spatial ray, with four valid and nonzero polarization terms. Actual SDK positions agree bitwise with Float32 physical port coordinates, TX [0,0,2] m and RX [4,1,1.5] m. The saved world attitude is zero at TX and RX. The configured TX is TR 38.901 VH and the RX is isotropic crossed polarization, with 16 tones at 30 kHz spacing around 3.5 GHz. The worker also validates TX orientation against the platform's Float32 angles at runtime. This experiment does not sweep attitude or independently calibrate arbitrary pattern and polarization configurations.

| Case | Length / delay | Complete CIR → CFR NMSE | V1/V3 reference and V2 direct/cached physics NMSE | Median residual phase |
|---|---:|---:|---:|---:|
| Pure LOS | 4.153312 m / 13.853956 ns | 3.10e−14 | 2.17e−10 | 1.47e−5 rad |
| Single ITU concrete reflection | 5.408327 m / 18.040238 ns | 2.91e−14 | 3.31e−10 | 1.73e−5 rad |

The LOS contribution has no interactions. The slab contribution has one specular interaction at approximately (2.285704, 0.571425, 0) m, a 0.2 m ITU concrete slab, and no direct contribution. The absolute geometric delay discrepancy is at most 1.2 femtoseconds in the two exports. Gain errors are approximately 2.6e−6 dB and 3.6e−5 dB respectively. Offsets use the negative exponential and the stored carrier-included path coefficient once. Deliberately reversing only the offset sign increases the NMSE to 5.80e−4 and 9.83e−4. Adding carrier phase a second time gives NMSE 3.995 and 0.733. The V2 fixed virtual-site quadrature has NMSE 18.1 for the slab. This untrained site demonstration illustrates the limitations of the representation and is not a comparison of trained Town02 models.

Total worker wall time was 4.399 s. Native solve/JIT/update/capture took 0.854 s for LOS and 1.135 s for the slab, separate from logged scene initialization of 0.718 s and 0.025 s. Small-scene SDK path files were 7,183 and 7,248 bytes. These two cold, one-link measurements provide no estimate for dynamic city throughput or process VRAM.

## Run the existing staged studies

Use the same GPU 0 only if allocated for these diagnostics. The two V3 commands compare the original source and runtime against the smoke receipt. Output directories must be new.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/research/nwt_native_worker \
  ma artifacts/neural_sim_v3/ma-gpu-formal 180 \
  --native-input artifacts/neural_sim_v3/smoke-gpu
CUDA_VISIBLE_DEVICES=0 scripts/research/nwt_native_worker \
  town artifacts/neural_sim_v3/town-gpu-formal 300 \
  --native-input artifacts/neural_sim_v3/smoke-gpu
```

The MA run captures the original 18 same-time legal states and nine repeat, seed and ray-budget probes. Its online side-by-side evaluation uses only the control anchor and candidate physical state. The cached geometric baseline selects plane sequences through anchor geometry. The path-supported model keeps only native-observed, finite specular support with per-link visibility, exact path distances, polarization and material response. The angular baseline uses anchor path coefficients, first and last ray directions, and port displacements. It keeps the anchor gain and polarization fixed, so an isolated yaw can expose its limit. Retrospective path matching can use query geometry to attribute error, and its results are kept separate. Candidate regret is evaluated with original SDK CFR using the same first-RX equal-power MRT rule with a 1e−4 bit/s/Hz tie tolerance. The controlled group measures local extrapolation, not independent-scene generalization.

The Town run uses one dual-polarized spatial TX and RX on the actual static Town02 map, with native tracks and materials. It captures no-actor and four vehicle material models at three witness times plus the four same-time micro-actions. The audit checks the LOS sequence, confirmed path contributions from named vehicle components, native phase and power changes, and budget timings. A successful worker process may still yield no observed vehicle reflection in this link and ray budget.

Use the CPU reader in the shared checkout to reproduce numerical diagnostics.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=artifacts/neural_sim_v3
.venv-full/bin/python scripts/research/nwt_native_results.py smoke "$f/smoke-gpu" --out "$f/formal-study/smoke-recheck.json"
.venv-full/bin/python scripts/research/nwt_native_results.py ma "$f/ma-gpu-formal" --out "$f/formal-study/ma-audit.json"
.venv-full/bin/python scripts/research/nwt_native_results.py town "$f/town-gpu-formal" --out "$f/formal-study/town-audit.json"
```

## Reduced and Full64 cost experiment

The small V3 `town` CLI is a witness run. It does not accept Full64 selection. The separate one-pose experiment `scripts/research/nwt_array_diagnostic.py` directly reuses the frozen `NativeRT`, path sink, actor installer, material binding and unchanged solver. The CPU plan and actual mechanic pose are checked with one panel, 4 TX and 2 UEs for the reduced case and with 16 panels, 64 TX and 40 UEs for Full64. Both preserve the original single-polarization RF settings, 64 tones, depth 3 and 100,000 rays per source. Run the performance experiment only after the shared Town witness is audited and a new device/wall/disk budget is known. The native actuator evaluation time for both cases is 0.45 s. The performance links use the main original array and UE geometry, which differs from the cross-road witness link.

```bash
.venv-full/bin/python scripts/research/nwt_array_diagnostic.py --plan
# With the authorized caps assigned to the three shell variables.
CUDA_VISIBLE_DEVICES=0 timeout --kill-after=5s "${APPROVED_WALL_S}s" \
  .venv-full/bin/python scripts/research/nwt_array_diagnostic.py \
  --smoke artifacts/neural_sim_v3/smoke-gpu --town artifacts/neural_sim_v3/town-gpu-formal \
  --out artifacts/neural_sim_v3/arrays-gpu-formal --max-seconds "$APPROVED_WALL_S" \
  --disk-mib "$APPROVED_DISK_MIB" --allocator-mib "$APPROVED_DRJIT_MIB"
```

The cap checks the Dr.Jit allocator watermark between chunks. It is not a hard cap on all process VRAM. The diagnostics record actor/receiver update and model installation separately where available, and record measurement scopes for trace plus TX setup, CIR/CFR plus path gathering and serialization, and actual disk bytes.

## First native training dataset

The cost pilot precedes any large run. A candidate initial design is 50 independent environment/pose groups × 6 legal paired actions = 300 states, with 32/8/10 groups reserved for train/validation/test. Use reduced arrays for coverage and retain separately measured Full64 verification groups. Prespecify scene, trajectory/time-block, initial pose and UE region splits. Keep observation windows adjacent to a withheld event out of training. With one vehicle trajectory, describe test events as withheld time blocks. A claim of trajectory transfer needs a separately aligned native trajectory held out entirely. Require a control row and checksums for every group, actual endpoint states, material and solver settings, and either full CIR evidence or an explicit diagnostic path export policy. Keep repeat-noise calibration separate from learned samples and version the independent test set before training.

Raw Full64 complex64 CSI is 1.25 MiB per state, or 250–625 MiB for 200–500 states, excluding state, serialization overhead and paths. Estimate total GPU seconds and disk from measured reduced and Full64 case timings, measured path file sizes and group composition. Reserve separate budget for cold compile and independent validation. Two one-link smoke samples are not enough to authorize or predict any such run.

Only design Neural Wave Evolution or Innovation after the original-SDK evaluation identifies a stable residual above repeat noise that affects decisions. A low aggregate channel error alone does not establish comparable action fidelity. Decline a same-accuracy acceleration or World Model viability claim until native regret and complete candidate-query costs are measured. V1 and V2 frozen image-based checkpoints remain historical context outside this native smoke configuration.
