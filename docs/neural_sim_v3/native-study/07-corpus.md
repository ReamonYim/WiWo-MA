# 7. Formal dataset and training plan

## What can be budgeted now

The 19-state Town02 experiment is the single-link witness. **No Full64 compute receipt was present at report time.** Its 30.20 s wall time and per-state latency cannot be scaled directly to 64 TX ports, 40 UEs and 64 tones. The approved two-pose diagnostic must establish actual runtime, path disk and allocator scope first. [Diagnostic implementation](../../../scripts/research/nwt_array_diagnostic.py)

For Full64 complex64 CSI, the exact raw payload is 1,310,720 bytes/state. Native data policy saves the full path table for controls and all members of the 25% visibility-event groups, approximately 37.5% of solves. Let *t* be seconds per state for the relevant mix of paths and CSI-only queries, *P* the representative disk MiB of a recorded path table, and *I* cold initialization and installation. These coefficients exclude queue, overlap and HDF5 I/O penalties. They convert directly once a valid cost measurement exists. Multiple cards are a scaling scenario only.

| Distinct physical solves N | Raw CSI GiB | Raw metadata GiB | Path GiB | Total card-hours before startup | Ideal elapsed h on 2 / 4 cards before startup |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.610 | 0.016 | 0.183 P | 0.1389 t | 0.0694 t / 0.0347 t |
| 2,000 | 2.441 | 0.064 | 0.732 P | 0.5556 t | 0.2778 t / 0.1389 t |
| 10,000 | 12.207 | 0.322 | 3.662 P | 2.7778 t | 1.3889 t / 0.6944 t |
| 50,000 | 61.035 | 1.612 | 18.311 P | 13.8889 t | 6.9444 t / 3.4722 t |

One card elapsed before startup equals the card-hours column. With G cards, add one startup *I*/3600 to ideal wall time and G times that to reserved card-hours. Sum raw CSI, raw metadata and the path term for the pre-HDF payload budget. Document compression ratio, dataset/index overhead, output chunk sizes, startup, mechanics and downtime separately from the first representative shard. The metadata estimate uses 29,076 bytes/physical state and a 33,312-byte configuration shared by six labels. If N denotes independent control groups rather than total distinct solves, multiply variable costs by six. Different actions from one group do not increase independent environment count.

Use the frozen-command test first with an explicitly authorized single device. Do not interpret the first Full64 pose as a stable P95. Time the first few diverse, bounded diagnostic poses and log per-group and per-frame cost. At 500 states instrument broad coverage and path convergence. At 2,000 confirm repeatability and compare 100K/1M models. Consider 10,000 only after the residual and screening gates show a held-out improvement. A 50,000-state campaign needs more independently aligned scenes/vehicle tracks and a throughput and disk budget from multiple real shards.

## Coverage and leakage separation

The geometry audit covered six archived OneCar routes and found 562 candidate sites with clear–blocked–clear line intersections. This audit confirms local roadway frame alignment and visibility witnesses. It does not establish native RF labels at those sites. The concrete seed plan proposes whole-route train/validation/test splits of Straight 1, Straight 2, Corner 1, Corner 2 / Straight 3 / Corner 3. The earlier Town02 diagnostic route stays on the training side. Archive plans bind route hashes, and the partial controls are timed at exact shared ticks with real mechanics. Independent native groups are limited by scene and trajectory diversity; random jitter around the same witness is not a new environment.

The initial executable plan covers global pose/UE variations, local action pairs, vehicle motion, visibility events, and separately locked test routes. Each group has one control, positive/negative translation, positive/negative yaw, and a combined action. The Full64 group can also vary two panels. Use independent preflight coverage and add groups near native-deep fades or genuinely observed vehicle interactions in training areas only. Do not change a held-out route and then count it as the final independent test. Reduced-array UE measurements can cover related cross-road regions but the Full64 preset retains most main-network UEs, so independent UE deployment is a separate test. Use solver provenance and preserve all rejected candidates, paired snapshots and initial scene/port configurations.

## Executable pipeline

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=artifacts/neural_sim_v3
r="$f/formal-analysis/verified"
.venv-full/bin/python scripts/research/nwt_corpus.py plan \
  --routes "$f/formal-analysis/route-preflight.json" --groups 84 --scale reduced \
  --out "$r/reduced-84-plan.json"
.venv-full/bin/python scripts/research/nwt_corpus.py shard \
  --plan "$r/reduced-84-plan.json" --split train --start 0 --count 4 --preflight
.venv-full/bin/python scripts/research/nwt_budget.py \
  --arrays "$f/arrays-gpu-formal" --out "$r/budget-after-full64.json"
```

After the receiver of the authorized array diagnostic verifies the result, run an assigned shard of a frozen plan. The path sink, material adapter, RT engine and mechanics are reused. Resource variables refer to the approved current allocation. Keep each split, device and group interval in its own new output path.

```bash
CUDA_VISIBLE_DEVICES="$APPROVED_GPU" timeout --kill-after=5s "${WALL_S}s" \
  .venv-full/bin/python scripts/research/nwt_corpus.py shard \
  --plan "$r/reduced-84-plan.json" --split train --start 0 --count 4 \
  --out "$f/native-first-train-shard-000" --smoke "$f/smoke-gpu" --arrays "$f/arrays-gpu-formal" \
  --max-seconds "$WALL_S" --disk-mib "$DISK_MIB" --allocator-mib "$DRJIT_MIB"
```

This sequence preserves one control and five same-time actions. It emits unnormalized complex64 and per-user RX masks, tones, actual physics and commands, environment information, and selected complete CIR/path tables in HDF5. The original diagnostic artifacts are kept separate. Only fully committed groups can be admitted to training. The CPU preflight passed a reduced group in each split and a Full64 training group, six states per group, using the archived 24-group revision-2 plans. The CUDA corpus stage has not run.

## Training protocol

Lock test shards before constructing anchors; never load test paths, labels or model decisions in retrieval, curriculum, weight selection or active sampling. Start with a deterministic support union and a Direct Neural complex CSI benchmark. Use about 100K and 1M parameter scales first, with matched inputs, RT data budget and wall clock. A 5M/10M geometry model is warranted only if a reduced learnable proposal exhibits reproducible gains and the validation curve shows capacity, rather than data or provenance, is the bottleneck. Fit train-only normalization. Tune weighted complex H and same-group ΔH errors, circular phase error where both magnitudes are supported, blockage/path coverage, and end-user Gram or rate errors against native CSI; exclude effects below measured per-class repeat tolerances. Preserve per-user error distributions, cold and warm timings, data-generation cost, CPU mechanics and GPU batched synthesis, and score all action choices with an independent frozen native CFR. The native archive currently contains no actual training shard and cannot support a city-scale neural claim.
