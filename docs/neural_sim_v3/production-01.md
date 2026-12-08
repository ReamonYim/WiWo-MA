# AC-NES V3 | First production batch and multi-anchor evidence

The first corpus has **84 mechanically validated control groups and 504 planned original-RT solves**. The shared directory has no measured Full64 receipt and no production HDF5 shard at this report revision. The steps below assume authorized GPU time for each invocation. The CUDA runtime already validated in the server terminal is unchanged. No original diagnostic result or previous paper experiment was overwritten.

## 1. Native Full64 cost

The two-pose probe uses the existing V3 scene compiler, actor mesh, legal motion and frozen CUDA NativeRT. Original Full64 has 16 four-element panels, 64 distinct, non-synthetic V-polarized TX ports, 40 UEs with one physical V-polarized isotropic RX port each, 64 tones at 30 kHz spacing and a 2.8 GHz carrier. TX uses TR 38.901. Reduced has 4 TX, 2 RX UEs and the same 64-tone definition. The baseline propagation profile is LOS and specular depth 3 with 100,000 rays per spatial TX and native chunks of four TX. Timestamps 0.90 s and 1.20 s differ in actor position. The second has a mechanically attained motion with two panels in Full64.

Use this command on the GPU-visible user terminal if the listed GPU 0 and limits are approved.

```bash
cd ~/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
f=artifacts/neural_sim_v3
p="$f/production-01"
timeout --kill-after=5s 600s .venv-full/bin/python scripts/research/nwt_cost_probe.py \
  --smoke "$f/smoke-gpu" --town "$f/town-gpu-formal" --out "$p/cost-gpu-0" \
  --max-seconds 600 --disk-mib 2048 --allocator-mib 16384
.venv-full/bin/python scripts/research/nwt_batch_admission.py \
  --cost "$p/cost-gpu-0" --plan "$p/reduced-72.json" "$p/full64-12.json" \
  --out "$p/measured-admission"
```

The older one-pose `nwt_array_diagnostic.py` receipt may be passed to admission separately. Its path-inclusive times have no steady-state interpretation. The paired probe logs scene startup, actor install/update, mechanical progression, first CUDA trace, repeat warmed CSI-only, synchronized trace/TX setup, CFR and path capture/write, serialized bytes, Dr.Jit allocator watermark, and a sampled own-process GPU memory peak where NVML exposes the PID. Process peak is a sampled lower bound. Each paired export is required to reconstitute the original complex CFR before the case counts as completed.

The reduced probe changes one setting at a time at the second pose. It measures depth 2 and 4, a different seed, 200,000 rays/source, configured-material diffuse reflection, edge diffraction and refraction. The original imported material recipe provides no calibrated vehicle roughness. Diffuse with those materials cannot substitute for measured or fitted rough-surface parameters. The admitted receipt records profile-specific sensitivity, not global convergence certification. The previously measured 19-state one-link witness cannot supply the Full64 timing, VRAM or production storage estimate.

## 2. First original-RT shards

| Frozen plan | Controls, by train / validation / test | Total solves | Full CIR/path outputs |
|---|---:|---:|---:|
| reduced-72.json | 50 / 10 / 12 | 432 | 232 |
| full64-12.json | 8 / 1 / 3 | 72 | 37 |
| Total | 58 / 11 / 15 | **504** | **269** |

The six members of each control group share exact UE state, vehicle state and query time. Trajectories are separated by the previously audited route splits. Each plan file enumerates shard intervals under `proposed_shards`; a slot is identified by scale and fold as well as interval. Explicit reduced-array event triplets hold the roadside placement while the actor moves through candidate clear, blocked and recovered stages. Full64 preserves the original transmitter site and varies vehicle state and a UE location, so the same LOS sequence is not guaranteed there. There are six additional reduced reflection-oriented placements. These are placement/control geometry and lawful mechanical tests. Native deep fades, buildings-to-vehicle paths, independently useful signal diversity and broad cross-axis coverage still depend on the measured corpus. The archived coherent road multiplicity makes path labels necessary in more than the provisional 37.5% of this batch. Joint two-panel motion is included in Full64. The 84 control groups are not 84 independent trajectories or buildings.

After admission is written, inspect `cost_and_shards` in its JSON before selecting an authorized shard. The commands below are the first reduced training shard of 48 states and the first Full64 training group of six states. Use the listed ceilings only within the actual authorization. The same path **in the project working tree** is required because Town02 scene XML contains absolute mesh locations. Choose separate fresh output names for later shards.

```bash
f=artifacts/neural_sim_v3
p="$f/production-01"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 timeout --kill-after=5s 600s \
  .venv-full/bin/python scripts/research/nwt_launch_shard.py \
  --plan "$p/reduced-72.json" --split train --start 0 --count 8 \
  --smoke "$f/smoke-gpu" --arrays "$p/measured-admission" --out "$p/reduced-train-000" \
  --max-seconds 600 --disk-mib 1024 --allocator-mib 16384
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 timeout --kill-after=5s 600s \
  .venv-full/bin/python scripts/research/nwt_launch_shard.py \
  --plan "$p/full64-12.json" --split train --start 0 --count 1 \
  --smoke "$f/smoke-gpu" --arrays "$p/measured-admission" --out "$p/full64-train-000" \
  --max-seconds 600 --disk-mib 2048 --allocator-mib 16384
```

The Full64 plan normally allocates two groups per interval. If the one-group first shard is used, the unrun part of that first interval is `--start 1 --count 1`. Keep validation and test in their own output directories and do not use their path labels for memory. Inspect the completed `run.json` and `native.h5` markers for each interval before combining them. Partial groups are not training examples. Train first on reduced and independently evaluate the Full64 nominal allocation. Expand to 2,000 only after measuring native output coverage and the variance of candidate retrieval under a sufficiently stable labeled propagation profile. Expand to 10,000 only after demonstrating held-out CSI/ΔH and decision gain at equal candidate budgets. A 50,000-state campaign would require wider geometry, genuine vehicle-scattering labels, allocator/disk receipts, and a separately authorized schedule.

## 3. Deterministic multi-anchor archive experiment

The archived one-link experiment keeps `nominal_0` and the offline no-actor reference `no_actor_0` as the only source anchors. It queries `nominal_1` and `nominal_2` using physical poses and actual mesh visibility. Neither later frame is read into the candidate memory. This is a controlled re-use of the previous diagnostic, not the production test split.

| Selector / transport | Entry absolute CSI NMSE | Recovery absolute CSI NMSE | Recovery ΔH NMSE |
|---|---:|---:|---:|
| Single reference | 0.2281 | 0.1181 | ~1 |
| Nearest two, nearest packet per support | 0.2281 | 0.1181 | ~1 |
| Deterministic archived-packet union | 0.1064 | 3.12e−14 | ~1 |
| Deterministic finite-plane union | 0.2278 | 0.9109 | ~1 |
| Budgeted archive union, four families/link | 0.4960 | 5.24e−5 | ~1 |

A packet union retains one entire packet from an actual anchor. It selects higher multiplicity first, then geometric proximity. This is enough to get the final channel right at recovery, but globally applying the larger packet at Control overpredicts its channel by NMSE **0.274**. Recovery ΔH therefore remains unresolved. Choosing only one finite planar branch per support underpredicts the native recovered coherent field by NMSE **0.911**. These baselines identify conditional membership, coherent support and representation as gaps before crediting a learned method.

The KPIs include finite candidate validity, coherent CSI, same-group relative differences and native scores. For the actual available one-link historical timing scope, 8/32/128 sequential repeated queries of two known poses run at approximately 10.38/s with a four-family budget. This is query-only, without mechanics. A separate timing artifact profiles 8/32/128 distinct lawful action branches from a fixed pre-command snapshot. Totals were 2.00/7.96/31.85 s, or about 4.0 branches/s. At 128, median mechanics was 104.1 ms and median channel query was 145.5 ms. These are one-link CPU timings for branches without independent native truth. No equal-quality Full64 speedup is established.

## 4. Path identity and learning target

Preserve original SDK rows. The analysis groups candidate locations by spatial link, ordered interaction type/object and primitive sequence. Within each family, complete-link geometric, delay and angular tolerances produce a sensitivity curve, rather than erasing duplicates. On the recovered archived state, the densest road family contains **40** original rows. Their vertices span approximately 3.28 cm and their delay span is about 21 fs. At the 1 cm tolerance, coherent aggregation changes native CFR by **3.11e−14** NMSE in this band; discarding all but one member per cluster yields **0.773** NMSE. Capture metadata and original precise delays remain untouched. Repeated geometry alone does not prove identical physical propagation; convergence under new conditional seeds/mechanisms is still required. Near-zero or unstable differences should be masked before any neural score can learn them.

`nwt_proposal.py` implements a shared 100K/1M-class NumPy ranker. At inference each support has physically measured link context, current port/actor geometry, material descriptors and a train-only anchor prior. The score controls selection within the same per-link budget used by the deterministic heuristic. For selected support geometry, exact finite-plane reflection and the current scaled antenna, Jones, material, spreading and carrier/baseband phase operators run before complex coherent summation. Candidate geometries are gated against static and moving-mesh visibility. The model cannot invent an unrestricted new ray outside the stored supports.

In training, the memory is built from training controls, with leave-one-group-out construction for each supervised training example. A target combines native family support with the positive coherent removal effect. For example, if a predicted candidate contribution is `v` and residual is `e = Hnative - Hphysical`, use the energy increment `||e+v||² - ||e||²`. The action term uses the same expression with paired ΔH and a relative energy floor. Paths absent from the library are tracked as coverage failures. Evaluation `nwt_proposal_eval.py` uses a fixed withheld test after selecting on validation. It compares single, nearest, union, deterministic vs proposal at the same budgets, and a learned direct MLP, with all rewards scored by original native CFR.

For the first complete reduced train and validation shards:

```bash
f=artifacts/neural_sim_v3
p="$f/production-01"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-full/bin/python scripts/research/nwt_proposal.py fit \
  --train "$p/reduced-train-000" --validation "$p/reduced-validation-000" \
  --capacity 100k --epochs 12 --seed 1337 --out "$p/proposal-reduced-100k"
# Pass the measured relative repeat-noise floor and the untouched test shard.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-full/bin/python scripts/research/nwt_proposal_eval.py \
  --train "$p/reduced-train-000" --validation "$p/reduced-validation-000" --test "$p/reduced-test-000" \
  --proposal "$p/proposal-reduced-100k" --noise-floor "$MEASURED_RELATIVE_REPEAT_FLOOR" \
  --out "$p/proposal-reduced-independent-test.json"
```

Choose validation/test shard suffixes consistently when invoking `shard`. The train path can list multiple completed dirs for the same frozen corpus scale. The corpus and model training have not yet run on new native labels. The matching-budget, fallback and break-even questions remain open, so the current evidence does not establish Contribution 1's neural gain or readiness for World Model training.
