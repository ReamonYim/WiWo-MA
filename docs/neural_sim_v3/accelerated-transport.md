# Full64 training and finite transport on the frozen native corpus

The accelerated entry point consumes the existing 504-state release. It
checks the merged fold digests and reads train and validation before
fitting. It opens test after completing the proposal and Direct CSI
fits. The original CPU run directories, Reduced results and native
archives remain the inputs and references. Accelerated outputs go under
`corpus-504/accelerated/`.

## Profiling the original computation

The original 100K checkpoint is complete. The weights and receipt match
their saved SHA-256 values, the receipt contains 12 validation epochs,
and the native fold and seed match. Its receipt measured 247.02 s from
the start of the training loop through the final validation budget
comparison. The user's approximately 25 min includes earlier HDF5,
scene and supervision preparation. The interrupted 1M run left no
usable checkpoint in the original directory.

The original NumPy/SciPy path was profiled on the frozen Full64
validation Control. The corpus has 8/1/3 Full64 train/validation/test
groups. The one validation Control had 13,887 proposal candidates.

| Original CPU operation | Measured time |
|---|---:|
| Train fold read, path decoding and CIR reconstruction | 16.38 s |
| Validation fold read and checks | 0.73 s |
| Scene and training Anchor memory compilation | 48.50 s |
| Validation supervision for one state | 38.71 s |
| One original 1M forward for the state | 0.759 s |
| One original 1M backward and Adam update | 1.252 s |
| Original 1M budget-8 query under cProfile | 31.82 s |

The instrumented query spent 24.92 s in candidate execution (78.3%),
6.17 s in scoring and feature building (19.4%) and 0.73 s in
retrieval (2.3%). Nested measurements within those steps were 16.41 s
in the per-path antenna and reflection fields, 5.39 s building
candidate features, 3.37 s in visibility, 2.61 s in finite intersections
and 0.75 s in the network. These nested times are parts of the total.
The profile captured 17.7M Python calls. The instrumented timings and
the uninstrumented parity timings below were separate runs.

The legacy MLP already scored the candidates for one state in a single
NumPy call. It repeated the same features and forward for the three
candidate budgets. Each of the paired states also re-executed its
Control's transport for training supervision. The legacy epoch loop
reused the prepared labels but normalized each input again and ran the
same single-threaded model path during validation. Both capacities
built their own memory and supervision. The independent CPU evaluator
executed overlapping physical candidates separately for each model
and budget.

## Computation and numerical contract

- The scientific process reads the pinned native data with the
  project's Python 3.11 environment. The tensor worker uses the
  existing `pointnet_gpu` Python 3.10 environment and its PyTorch
  2.11.0+cu126 build. Only array and metadata messages cross the local
  process boundary.
- Candidate retrieval, features, finite triangle intersections and
  rotations are batched. The static BVH is shared for all anchors and
  requests. The same compiled traversal also handles the vehicle
  mesh, with geometry transformed to the current actor frame. The
  optional CPU thread pool partitions only large static BVH query
  arrays.
- Train-only Controls establish the memory. Corresponding Control
  contributions are reused while constructing supervised
  counterfactual states. Raw paths remain in the input HDF5. The private
  cache stores the actual normalized candidate features and coherent
  removal targets once for both capacities. It also stores Direct
  inputs and targets. The network sees the same state-level softmax,
  loss, Adam update order and seeds. `--chunk-rows` slices tensor work
  while keeping one normalization and one Adam update per physical
  state.
- CPU mode batches the reference wave functions. CUDA mode places
  direction, V/V antenna fields, TE/TM slab response, free-space
  spreading, passband phase and coherent accumulation on CUDA tensors.
  Float64 geometry and complex128 wave accumulation preserve the
  carrier-plus-subcarrier phase convention. The accelerated path is
  scoped to the frozen TR 38.901 TX, isotropic RX production setting,
  with one V receive port per user.
- A single-state online query computes live support and only executes
  candidates selected for its budget. Action batches share one score
  submission for each group of states, with distinct geometry and
  visibility checks. The held-out evaluator shares physical packets
  across overlapping selections within the same state. Reported
  offline test time and live query time measure these separate
  workloads.
- `resume.pt` saves the current epoch, model, Adam state, RNG and
  best-validation state atomically. `weights.npz` and `fit.json`
  are issued after the final epoch. The legacy 100K weights are
  verified and loaded directly. The 1M run starts a fresh fit.

## Measured CPU parity and profile

With the same saved 100K weights and the same candidate order and
budget, the old uninstrumented query took **21.562 s**. The accelerated
CPU query took **0.544 s** on the same validation state, or **39.6×**
for the channel query. Both selected 13,770 candidate families and
retained 13,048, in identical order. The logit maximum absolute
difference was **1.33e-15**. Complex CSI NMSE between implementations
was **8.83e-28**. The new CSI's native-reference NMSE was **0.05842**
at this state and budget.

| Accelerated online CPU step | Time |
|---|---:|
| Retrieval plus vectorized features | 0.0158 s |
| Batched 100K scoring plus ranking | 0.0963 s |
| Finite intersections | 0.0138 s |
| Static and dynamic visibility | 0.2727 s |
| Electromagnetic fields | 0.1090 s |
| Coherent synthesis, assignment and output timing | 0.0240 s |

Validation supervision took **0.511 s**, compared with **38.708 s**
using the scalar transport. Feature and supervision arrays agreed
within the comparison's numerical tolerances. The Torch field and
complex synthesis functions also passed separate Float64 CPU checks
at orders 0, 1 and 3. On an archived Full64 Control, positive
translation and joint action, the complete Torch wave path agreed
with the scalar implementation to at worst **2.19e-27 CSI NMSE**.
The two paths agreed on all selected supports, the native action
decision and regret. The difference in action ΔH NMSE was at most
1.4e-13, and the P95 of the per-CSI phase difference was at most
2.32e-15 rad. On that Control, four static BVH workers took a median
0.248 s for visibility over three passes, compared with 0.701 s using
the same compiled kernel with one worker. Both produced identical masks
and fields. CUDA requires the GPU-visible terminal and must record
actual device timings, memory and the parity figures there.

## Completed Full64 CPU training and held-out test

The full accelerated CPU run finished in **362.22 s** from invocation.
It reused the SHA-verified 100K proposal, trained the 1M proposal for
12 epochs, trained the capacity-matched Direct CSI baselines and
evaluated 18 states from three independent native test groups.
Train and validation cache construction took 17.42 s for proposal
supervision and 0.93 s for Direct features. Both caches occupied
approximately 201 MiB. The test model comparison took **27.81 s**
after reading the test fold. Host peak RSS was approximately **2.07 GiB**
in the scientific process. CPU epoch timing used eight Torch threads
and four optional BVH workers.

| Fit | Parameters | Median train epoch | Median validation per epoch | Sum of train and validation times |
|---|---:|---:|---:|---:|
| Proposal 100K | 101,537 | Archived | Archived | Reused |
| Proposal 1M | 997,777 | 14.77 s | 0.216 s | 178.65 s |
| Direct 100K | 141,488 | 0.531 s | 0.050 s | 7.10 s |
| Direct 1M | 1,126,808 | 2.836 s | 0.235 s | 37.12 s |

Across the completed 1M epochs, forward including loss took 75.58 s
and backward 99.01 s. Gradient clipping and Adam took 1.45 s. The
best validation epoch was 5. A separate one-update check used 256
candidate rows from the real Full64 cache. The two losses agreed to
3.6e-15 and softmax probabilities to 8.7e-18. The softmax translation
gauge left an output-bias difference of 4.3e-10 after Adam.
Resume restored the optimizer and reproduced the saved history.

| Full64 held-out method | Median CSI NMSE | Median action ΔH NMSE | Median native regret (bit/s/Hz) |
|---|---:|---:|---:|
| Single Anchor | 0.04966 | 0.44246 | 0 |
| Nearest two Anchors | 0.04966 | 0.44398 | 0 |
| Full deterministic union | 0.05038 | 0.44951 | 0 |
| Deterministic, budget 8 | 0.05026 | 0.44937 | 0 |
| Proposal 100K, budget 8 | 0.05026 | 0.78934 | 0 |
| Proposal 1M, budget 8 | 0.05027 | 0.79022 | 2.10e-5 |
| Proposal 1M, budget 16 | 0.05038 | 0.44951 | 0 |
| Direct 100K | 0.66508 | 2.12229 | 0 |
| Direct 1M | 0.22299 | 13.93506 | 0 |

At budget 8 the deterministic retrieval has the strongest action
fidelity among the three matched-budget variants. The 1M proposal
agrees with the tolerance-best native decision in two of three groups,
versus three of three for the deterministic selector. At budget 16 the
1M proposal reaches the same measured errors as the full union. This
split provides no evidence that learned ranking improves action
fidelity or that it supports native-equivalent accuracy at lower
cost. The measured 39.6× engineering speedup uses identical model
weights and support policy and compares the two proxy implementations.

## Mechanical branch cost

The research wrapper retains the original controller, preflight, OBB
tests and continuous interval certificate. At each internal tick it
provides the exact positions, rotations, velocities and actors used by
the certificate. The public observation at the requested time still
uses the original full state builder. Eight distinct legal single and
joint-panel branches agreed in all observed fields. An illegal
out-of-workspace target was rejected and rolled back by both paths.
Median time per branch was **1.683 s** originally and **0.371 s** with
collision-only intermediate state. Replaying the shared history
took **9.04 s** originally and **1.62 s** with the research wrapper.

The integrated CPU benchmark used the archived 100K model, candidate
budget 8 per link and four Torch and BVH workers. Each row includes
mechanical branch advancement, candidate retrieval, scoring, live
geometry and coherent CSI synthesis. Shared history took 1.74 s
once and is reported separately. The batches had 8, 32 and 128
distinct physical TX states.

| Legal branches | Total warm wall | Branches/s | Median mechanics | Median channel |
|---:|---:|---:|---:|---:|
| 8 | 7.14 s | 1.120 | 0.363 s | 0.520 s |
| 32 | 28.88 s | 1.108 | 0.366 s | 0.532 s |
| 128 | 114.82 s | 1.115 | 0.368 s | 0.524 s |

## Run on one L40

Use an allocated GPU slot. GPU 0 is shown. The CUDA path requires a
synchronized tensor computation before emitting `tensor_ready`, then
records device name, allocated/reserved peak memory, process CPU time,
epoch training and validation, and separate forward, backward and
optimizer times. The saved wall measurements include transfer overhead.

```bash
cd ~/project/WiWo-MA
set -o pipefail
out=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/full64-l40-gpu0
mkdir -p "$out"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-full/bin/python scripts/research/nwt_accelerated.py run \
  --torch-python /root/anaconda3/envs/pointnet_gpu/bin/python --device cuda:0 \
  --threads 4 --bvh-workers 4 --scale full64 --epochs 12 --seed 1337 \
  --batch-sizes 8 32 128 --out "$out" | tee -a "$out/progress.jsonl"
```

Repeat the same command after an interruption. The output includes
fit receipts, the two Direct baselines, the reused 100K and newly
trained 1M proposal, and paired native metrics for all retrieval
budgets. `result.json` includes the legal-action throughput for
batches of 8, 32 and 128. The candidate batch profiler shares an
exact mechanical snapshot, independently checks each branch, and uses
live visibility and wave execution.

For an isolated CUDA-versus-legacy numerical and timing run, use
`benchmark` with `--check-supervision` and a separate output
directory such as `accelerated/full64-l40-parity`. This opens train and
validation only. The same entry point can use `--device cpu`.

The local evidence establishes engineering acceleration with the
current memory and physical geometry. Its scientific quality is
reported against the original native datasets. The reduced results
remain a reference: at eight candidates the two proposal capacities
and the deterministic method shared median CSI NMSE **0.998**,
median action NMSE **1.000** and median native regret
**0.00375 bit/s/Hz**. Higher model capacity alone did not resolve
the missing propagation support in that split.
