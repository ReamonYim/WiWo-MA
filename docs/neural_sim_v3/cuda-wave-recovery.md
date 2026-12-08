# Full64 CUDA wave recovery

## Failure and precision contract

`PhysicalWorld.state()` returns the platform's canonical Float32
TX/RX port positions and orientations. Reading the same saved samples
from JSON builds NumPy Float64 arrays by default. A live LOS candidate
previously retained Float32 through stacking, differencing and unit
direction, while SciPy supplied Float64 rotation matrices. The CUDA
matrix multiply requires matching dtypes. Reflection fields also need a
consistent dtype for their normals, angle, basis and material terms.

The host now promotes the canonical port coordinates before any
geometry subtraction, including the straight LOS leg. Finite
intersections, directions, rotation matrices, polarization bases,
material operands, optical path length and absolute frequencies are
evaluated in Float64. The tensor-worker interface independently
enforces Float64 for every real wave array and complex128 for
reflection, phase and accumulation. Promotion preserves the Float32
coordinate samples supplied by the platform and does not reconstruct
precision that was rounded during their original export. OFDM phase
is still evaluated once at the carrier plus the subcarrier offset.
No global Torch dtype changed. Neural scoring reads its input in the
stored model dtype. The existing Float64 checkpoints keep their
original dtype and ordered budget policy.

The online path sends a concatenated score request for a block of
actions, performs stable per-link budget ranking on the host, and
collects valid paths from the independent live geometries. One
`wave-batch` request groups those paths by reflection depth. The
worker computes and accumulates complex contributions within the
tensor process and returns final CSI only. Host candidate search and
BVH testing remain per state. There are two numerical worker
round trips per action block, one for scores and one for the wave
result. The offline fixed-state suite still shares physical packets
across its model/budget choices and uses its separate per-model
aggregation. CUDA event intervals cover H2D, compute and D2H. The
explicit synchronization wait is wall time and overlaps queued device
work. The output records copy byte counts and round-trip overhead
separately from geometric work.

## Archived L40 training and release checks

The original GPU 0 output directory contains three complete fits and
the source protocol and cache receipts. The prior 100K Proposal
checkpoint matches the frozen legacy digest. Each new weight export
matches the saved best-validation parameters in its original
`resume.pt`. The source check verifies the optimizer shapes,
moments, step counts, fold and seed identities, epoch history, and
the input cache SHA-256 values. L40 and CPU proposal features and
boundaries are identical. Their normalized train targets differ
by at most 1.94e-14. The Direct cache arrays agree exactly. These
caches were created from archived, already Float64 operands and
remain applicable.

| Model trained on NVIDIA L40 | Finished epochs | Adam steps | Sum of train epoch times | Peak allocated / reserved |
|---|---:|---:|---:|---:|
| Proposal 100K | Archived | Archived | Reused | Archived CPU |
| Proposal 1M | 12 | 396 | 30.289 s | 0.559 / 1.256 GiB |
| Direct CSI 100K | 12 | 576 | 2.662 s | 0.294 / 0.350 GiB |
| Direct CSI 1M | 12 | 576 | 9.810 s | 0.565 / 0.709 GiB |

The original stdout records all three test groups, with group wall
times of 13.59, 12.44 and 12.66 s. The old run kept metrics in memory
until the end of the action benchmark, so its `result.json` is absent.
The metrics below use the verified L40-trained weights, exact held-out
fold and repaired tensor computation replayed on CPU. Training
duration and CUDA memory above come from the original L40 receipts.

## Formal held-out Full64 results

Three groups and 18 states. The phase column is the median across
states of their P95 phase error over the existing valid phase mask.
Pairwise preference is the median of group means for resolvable pairs.
The regret column is median native regret in bit/s/Hz.

| Model | CSI NMSE | Action ΔH NMSE | Phase P95 (rad) | Pairwise preference | Regret |
|---|---:|---:|---:|---:|---:|
| Single Anchor | 0.04966 | 0.44246 | 2.642 | 1.00 | 0 |
| Nearest two Anchors | 0.04966 | 0.44398 | 2.642 | 1.00 | 0 |
| Full deterministic union | 0.05038 | 0.44951 | 2.650 | 1.00 | 0 |
| Deterministic, budget 8 | 0.05026 | 0.44937 | 2.649 | 1.00 | 0 |
| Proposal 100K, budget 8 | 0.05026 | 0.78934 | 2.648 | 1.00 | 0 |
| Proposal 1M, budget 8 | 0.05027 | 0.79022 | 2.649 | 0.50 | 2.10e-5 |
| Direct CSI 100K | 0.66504 | 2.12210 | 2.957 | 1.00 | 0 |
| Direct CSI 1M | 0.22378 | 13.95552 | 2.895 | 1.00 | 0 |

Holding the evaluator backend fixed at CPU, the two 1M Proposal
training backends selected the same best epoch and produced equal
held-out ranking metrics. The absolute difference in median
CSI NMSE was 6.39e-16 and in median action ΔH NMSE was 4.88e-14.
For Direct 100K the absolute differences were 4.08e-5 and 1.91e-4.
For Direct 1M they were 7.90e-4 and 2.05e-2. Median native regret
was unchanged for all these comparisons.

Warm online measurements on three Full64 validation poses used the
L40-trained checkpoint set and the CPU tensor worker. They include
the scientific/tensor-process interface, and exclude mechanical
advance and cold scene setup.

| Model | Median online query |
|---|---:|
| Single Anchor | 0.524 s |
| Nearest two Anchors | 0.522 s |
| Full deterministic union | 0.538 s |
| Deterministic, budget 8 | 0.412 s |
| Proposal 100K, budget 8 | 0.511 s |
| Proposal 1M, budget 8 | 0.774 s |
| Direct CSI 100K | 0.0336 s |
| Direct CSI 1M | 0.0760 s |

The live-state regression compared decoded Float64 samples to the
same canonical endpoints emitted as Float32. It checked 96 scalar
families across orders 0–3 and recovered the archived vehicle
visibility sequence clear, blocked, clear. At budgets 4, 8 and 16,
path order, action choice and native regret agreed. Worst proxy
CSI parity NMSE over the three states was 1.41e-27.

| Full64 legal actions with 1M, CPU replay | Warm wall | Actions/s | Median query | Score / wave requests |
|---:|---:|---:|---:|---:|
| 1 | 1.14 s | 0.875 | 0.769 s | 1 / 1 |
| 8 | 8.83 s | 0.906 | 0.734 s | 2 / 2 |
| 32 | 36.00 s | 0.889 | 0.753 s | 8 / 8 |
| 128 | 143.29 s | 0.893 | 0.746 s | 32 / 32 |

These runs advance the real constrained mechanics and give distinct
TX states at each tested action count. The warm totals include
mechanics, retrieval, live geometry, scoring, API traffic and coherent
CSI. The median mechanical time is about 0.365 s. The CPU replay
has no PCIe copies, so CUDA transfer, synchronization, memory and
end-to-end inference timings must come from the L40 finish receipts.

## Archived Reduced reference

The Reduced scores are the previous independent CPU results on 12
groups and 72 states, using the same phase, tie and regret summaries.
Query medians are from the original CPU evaluator. The new Full64
execution path is timed separately.

| Model | CSI NMSE | Action ΔH NMSE | Phase P95 (rad) | Pairwise preference | Regret | CPU query (s) |
|---|---:|---:|---:|---:|---:|---:|
| Single Anchor | 1.00000 | 1.00000 | 1.365 | 0.50 | 0.00375 | 0.0305 |
| Nearest two Anchors | 1.00000 | 1.00000 | 1.365 | 0.50 | 0.00375 | 0.0515 |
| Full deterministic union | 0.99798 | 0.99954 | 1.060 | 0.50 | 0.00375 | 0.412 |
| Deterministic, budget 8 | 0.99798 | 0.99954 | 1.060 | 0.50 | 0.00375 | 0.327 |
| Proposal 100K, budget 8 | 0.99798 | 0.99954 | 1.060 | 0.50 | 0.00375 | 0.344 |
| Proposal 1M, budget 8 | 0.99798 | 0.99954 | 1.060 | 0.50 | 0.00375 | 0.424 |
| Direct CSI 100K | 1.19696 | 1.00098 | 2.786 | 0.67 | 0.00266 | 0.000242 |
| Direct CSI 1M | 1.01238 | 1.00235 | 2.637 | 0.63 | 0.00527 | 0.001244 |

The repaired CPU entry also ran a separate Reduced live action
benchmark with its archived 100K Proposal and budget 8. The warm
1/8/32/128 action batches ran in 0.075/0.401/1.521/6.177 s, with
distinct actual TX states in each batch. The 128-branch rate was
20.72 actions/s. This measures mechanics and online propagation
on the reduced antenna layout.

## Finish on the original L40 slot

The `finish` command checks the completed fits and opens both original
caches read-only. It uses the same digest-bound split and releases
`independent-test.json` before the live benchmark. Each action
count has a separate atomic `legal-{n}.json` receipt. Repeating the
command reuses completed stages. The source directory and its failed
run log are preserved.

```bash
cd ~/project/WiWo-MA
set -o pipefail
root=artifacts/neural_sim_v3/production-01/corpus-504/accelerated
out="$root/full64-l40-gpu0-finish"
mkdir -p "$out"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-full/bin/python scripts/research/nwt_accelerated.py finish \
  --from-run "$root/full64-l40-gpu0" --out "$out" --device cuda:0 \
  --threads 4 --bvh-workers 4 --batch-sizes 1 8 32 128 \
  2>&1 | tee -a "$out/progress.log"
```

An explicit live numerical recheck and per-model warm timing can use
the same GPU slot after the finish run.

```bash
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-full/bin/python scripts/research/nwt_live_regression.py \
  --from-run "$root/full64-l40-gpu0" \
  --out "$root/full64-l40-live-parity.json" --device cuda:0
```

The dtype fixture exercises Float32, mixed and Float64 operands with
LOS and finite reflection packets and complex sums over two states.
Run it on the L40 with
`CUDA_VISIBLE_DEVICES=0 WIWO_TEST_TENSOR_DEVICE=cuda:0 .venv-full/bin/python -m pytest -q tests/neural_sim_v3/test_accelerated_wave_dtype.py`.
