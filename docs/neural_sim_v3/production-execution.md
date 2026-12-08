# Town02 native production run

## GPU 0 cost diagnostic

The archived run used the nominal vehicle material model and Sionna RT
2.2.0 CUDA. The common reference is 2.800 GHz, 64 tones at 30 kHz
spacing (1.92 MHz), V/V polarization, TR 38.901 TX and isotropic RX
patterns, real per-element device coordinates, LOS
and specular reflections through depth 3, and 100,000 rays per source.
There is one receive port per UE. The reduced case has one panel, four
TX ports and two UEs. Full64 has 16 panels, 64 TX ports and 40 UEs.
The archived physical poses include the moving vehicle at 0.90 s and
1.20 s. The second pose includes a settled legal MA intervention, on
two panels for Full64.

All 17 archived complex64 CSI files are finite and nonzero. The audit
matches the original source, Smoke, state, solver configuration and file
digests. Eleven path-bearing exports contain 41 original path chunks.
The independent CIR-to-CFR reconstruction used unaligned physical delays
and baseband offsets, with carrier phase already in the SDK coefficients.
The worst reconstruction NMSE was 6.02e-14. The two nominal Full64 values
were 2.96e-14 and 2.97e-14. The worst same-pose, same-policy CSI-only
versus complete-export NMSE was 2.04e-15. This is a floor measured on
these poses.

| Quantity | Reduced | Full64 |
|---|---:|---:|
| Cold scene initialization | 10.45 s | 8.28 s |
| One-time actor installation | 0.151 s | 0.145 s |
| First CSI-only solve after initialization | 14.67 s | 31.68 s |
| Warm CSI-only wall per state | 0.571 / 0.952 s | 11.501 / 12.024 s |
| Warm CSI-only geometry/receiver update | 0.215 / 0.204 s | 0.232 / 0.219 s |
| Warm CSI-only synchronized trace and TX setup | 0.353 / 0.743 s | 11.191 / 11.716 s |
| Warm complete-path solve | 0.667 / 0.594 s | 12.294 / 12.372 s |
| Complete-path CFR and capture within solve | 0.124 / 0.030 s | 1.027 / 1.075 s |
| Complete-path file writes after solve | 0.021 / 0.020 s | 0.337 / 0.336 s |
| Mechanical advance per pose | 0.196 / 0.097 s | 2.473 / 1.183 s |
| Raw complex64 CSI per state | 4,096 B | 1,310,720 B |
| Saved CSI NPZ per complete-path state | 4,711 / 4,725 B | 1,182,353 / 1,181,341 B |
| Saved path NPZ per complete-path state | 60,415 / 60,423 B | 1,187,846 / 1,191,503 B |
| Raw arrays in each path export, including per-chunk object maps | 1,029,392 B | 17,867,552 / 17,861,432 B |
| Peak CUDA Dr.Jit allocator watermark | 2.09 GiB | 5.22 GiB |

The full diagnostic worker took 179.12 s and saved 9,458,997 B across its
reduced and Full64 cases and probes. Trace timing includes the TX device
setup and CUDA synchronization. The receipt combines moving geometry and
receiver updates in one timing. The NVML sampler captured zero valid
worker-process memory samples, so process-level peak VRAM remains unknown.
The watermark measures the Dr.Jit allocator.

The two Full64 complete-path exports contain 11,900 and 11,849 compact
native rows. They contain 29 and 85 vehicle-involved rows, including 28
and 85 mixed vehicle/static rows. These are native V/V specular records
under the engineering material model. Native multiplicity is preserved.
The 19 previous single-link diagnostic states had different coverage
and remain archived.

### Propagation convergence and scope

The reduced same-pose, 200,000-ray probe changes the native row count
from 16 to 26 and reaches 0.3281 CSI NMSE against the base 100,000-ray
reference. At that pose, depths 2 and 4, the alternative seed and the
existing-material diffuse toggle produced the same CSI as the depth-3
base. Turning on diffraction or transmission changed CSI NMSE by 0.0132
or 0.0236 respectively. The diffraction probe took 43.64 s. The frozen
504 states use the original depth-3, 100,000-ray specular policy. Claims
about support discovery, model fidelity and acceleration are scoped to
that policy. Independent higher-budget reference states are still needed
to establish convergence on additional physical poses.

## Frozen corpus and budgets

The two plans expand to 84 independent Control groups and six
counterfactual states per group. A group shares actor geometry, UE
coordinates, scene, material model, solver settings and physical time.
Each Control and all the action states of the visibility-event cohort
retain complete path evidence. All 504 states retain original complex
CSI and physical metadata.

| Scale | Train groups | Validation groups | Test groups | States | Path-labeled states |
|---|---:|---:|---:|---:|---:|
| Reduced | 50 | 10 | 12 | 432 | 232 |
| Full64 | 8 | 1 | 3 | 72 | 37 |
| Total | 58 | 11 | 15 | 504 | 269 |

The schedule hashes both frozen plans and the verified reference
receipts. The route assignment is identical across scales. Training
uses Straight 1/2 and Corner 1/2, validation uses Straight 3, and test
uses Corner 3. The frozen plans sample local legal anchors and six
routes, so their first models will support an early feasibility
comparison within this design.

| States | Path states | GPU-hours on 1/2/4 cards | Projected wall on 1/2/4 cards | Raw with pose / measured-NPZ proxy |
|---:|---:|---:|---:|---:|
| 504 | 269 | 0.394 / 0.409 / 0.439 | 0.394 / 0.205 / 0.110 h | 0.934 / 0.142 GiB |
| 2,000 | 1,067 | 1.522 / 1.536 / 1.566 | 1.522 / 0.768 / 0.392 h | 3.709 / 0.563 GiB |
| 10,000 | 5,337 | 7.545 / 7.560 / 7.590 | 7.545 / 3.780 / 1.897 h | 18.532 / 2.813 GiB |
| 50,000 | 26,687 | 37.660 / 37.675 / 37.704 | 37.660 / 18.837 / 9.426 h | 92.675 / 14.063 GiB |

The comparison holds the 6:1 scale ratio, each scale's capture
proportion and RF policy fixed. GPU-hours count assigned worker time
including measured mechanical advance and one cold start per tier and
card. The measured-pose envelope for 504 on 1/2/4 cards is
0.462/0.239/0.127 h. Future groups can take longer, especially after long
CPU trajectory pre-roll. The storage proxy uses measured compressed NPZ
and physical-state JSON sizes. Actual HDF5 compression, storage for the
merged copy and artifacts retained from failed attempts must be measured
separately.

## Generate all 504 states

Choose one of the following commands for the resources allocated to this
project. Both address the same private corpus, so either can resume the
other after it exits. The repository and frozen assets are under
`~/project/WiWo-MA`.

**One L40, slot 0.** All 84 groups, with an estimated 1,419–1,664 s
before additional production overhead. The round and any retry share
the 2,700 s campaign cap.

```bash
cd ~/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-full/bin/python scripts/research/nwt_production.py run \
  --gpus 0 --wall-seconds 2700 --disk-mib 2048 --allocator-mib 16384 --attempts 2
```

**Four L40s, slots 0–3.** Each initial lane has 18 reduced groups and
3 Full64 groups, or 126 states. GPU 0 has an estimated 397–460 s of
worker time and a 40.5 MiB NPZ storage proxy. Each other lane has an
estimated 394–455 s and a 34.9 MiB proxy. All lanes and retries share
the 1,200 s campaign cap and the 2 GiB corpus checkpoint cap. The
16 GiB Dr.Jit watermark limit applies per worker. Workers check
limits at native checkpoints and the scheduler terminates overdue
processes. An in-flight write or solve can overshoot a checkpoint cap.

```bash
cd ~/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-full/bin/python scripts/research/nwt_production.py run \
  --gpus 0 1 2 3 --wall-seconds 1200 --disk-mib 2048 --allocator-mib 16384 --attempts 2
```

The default output is
`artifacts/neural_sim_v3/production-01/corpus-504/`. GPU assignments,
logs, return codes and any failed staging output are under
`attempts/<timestamp>-round-<n>/gpu-<slot>/`. Committed group HDF5
files and SHA receipts are under `groups/<scale>/<split>/<group>/`.
An entire group is verified before atomic publication. Repeating
either command skips SHA-verified groups and reassigns the rest.
The scheduler allows two attempts per campaign with the given
arguments. A completed run has exit code 0. Exit code 2 means a partial
corpus with its remaining group IDs in `run.json`. A corrupted committed
group raises an error and keeps the original for inspection.

## Release the folds and train

```bash
cd ~/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-full/bin/python scripts/research/nwt_production.py verify &&
.venv-full/bin/python scripts/research/nwt_production.py merge &&
.venv-full/bin/python scripts/research/nwt_post.py --scale reduced --epochs 12 --seed 1337
```

The merge requires all 84 groups and writes six independent, immutable
HDF5 folds with receipts. Run the same model command with
`--scale full64` for the Full64 pilot. The reduced scale has the
larger training set. Full64 currently has one validation group and
three test groups, so its estimates will have limited statistical
coverage. Model comparisons are separate by scale.

Each training run builds memory from the training Controls, fits both
proposal capacities on native groups, and uses validation to select
the checkpoint before opening the test fold. The test report recreates
the capacity-matched Direct CSI baseline using only training and
validation. It also compares single/nearest-two/union retrieval and
deterministic versus learned ranking at budgets of 4, 8 and 16 physical
families per spatial link. The ranker proposes families. The existing
physical transport executes finite-surface intersections, dynamic
visibility, phase, spreading and polarized reflection, followed by
coherent synthesis. Reports include group-level CSI and action errors,
native-reference preferences and regret, query components and family
recall on states with path labels. Logs and held-out output are under
`corpus-504/models/<scale>/seed-1337-epochs-12/`.

The current finite-surface executor can block cached static chains with
the moving vehicle. It cannot reconstruct the observed vehicle-mounted
reflector families. Missing such families is part of the measured
baseline and proposal scope. Raw native tables retain object sequence,
primitive, vertices, delays, complex coefficients and repeated slots.
The finite executor chooses one geometric representative for a given
family. Any loss from that representation is visible in the native
CSI and action metrics. The early repeat-noise threshold comes from
the archived fixed-pose cost comparison. Missing or unstable support
under a higher ray budget remains a separate issue.
