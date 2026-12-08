# Candidate coverage, native field reconstruction, and label stability

## Candidate-bank experiment

The corpus has 60 Reduced and 9 Full64 development groups. Each
has one Control and five legal actions. This study evaluates all
414 train/validation states with no use of the test fold. The
bank is built from labelled training Controls only, with leave-one-
group-out exclusion for training queries. A template has one
finite physical contribution per bank identity. Validity and
complex synthesis are recomputed at every queried state.

For each link, the oracle fits $h\simeq\sum_{i\in S}a_i$ with
$|S|\le K$, unit coefficients and fixed physical fields $a_i$.
Each state-optimized subset minimizes the absolute coherent
squared residual. The group-coupled variant keeps one support set
across the six configurations and minimizes mean normalized
state error plus mean normalized resolved action-difference error.
These objectives use native labels in order to measure diagnostic
headroom. The outputs do not train on the test fold and do not
represent online deployment quality.

Links with up to nine nonempty candidates use exhaustive binary
enumeration. Larger links use greedy addition followed by up to
four local add/drop/exchange steps. The report counts the exact
subproblems. Full64 validation solved 14,568/14,592 state-link
problems and 2,428/2,432 shared-link problems exactly. Reduced
validation solved all 288 state-link and 48 shared-link problems
exactly. The global aggregate includes approximate subproblems
where listed. The unbudgeted deterministic row adds every valid
bank contribution. The unbudgeted oracle is allowed to drop
contributions that interfere incorrectly.

Each cell below is median CSI NMSE / median action ΔH NMSE.

| Budget/link | Full64 validation deterministic | Full64 validation independent Oracle | Full64 validation paired Oracle | Reduced validation deterministic | Reduced validation independent Oracle | Reduced validation paired Oracle |
|---:|---|---|---|---|---|---|
| 4 | .05219/.22412 | .01148/.07594 | .01149/.18888 | .48020/1.000 | .42289/1.000 | .47998/1.000 |
| 8 | .05090/.20787 | .01143/.06619 | .01144/.18567 | .42648/1.000 | .42289/1.000 | .47998/1.000 |
| 16 | .05090/.20747 | .01143/.06619 | .01144/.18567 | .42594/1.000 | .42289/1.000 | .47998/1.000 |
| 32 | .05090/.20747 | .01143/.06619 | .01144/.18567 | .42594/1.000 | .42289/1.000 | .47998/1.000 |
| 64 | .05090/.20747 | .01143/.06619 | .01144/.18567 | .42594/1.000 | .42289/1.000 | .47998/1.000 |
| All | .05090/.20747 | .01143/.06619 | .01144/.18567 | .42594/1.000 | .42289/1.000 | .47998/1.000 |

On Full64 training at budget eight, deterministic, independent
and paired have median CSI / ΔH of .05014/.50816,
.01103/.27318 and .01107/.37474. Unbudgeted subset fits are
nearly the same. In Reduced training those numbers are
.90944/.95528, .65091/.87691 and .65216/.85198. Even a
label-aware oracle scarcely improves the median ΔH of Reduced
validation. The validation median has eight exact bank matches
for 99 native families. Full64 validation has 13,039 out of
13,041 native identities present and 13,012 valid. These carry
99.97% of *incoherent* native labelled power. Absolute coherent
accuracy remains limited by how the bank represents their fields.

For the Full64 validation group the deterministic and oracle
methods at budget eight all choose the native-best action and
have zero native regret. Reduced validation median native
regret is 0.00125 for all three variants at eight slots/link.
An independent fit of absolute fields can accentuate action error.
On Reduced `validation-000008/yaw_plus` its ΔH NMSE reaches
178.15. The shared objective's maximum across this fold is 1.073.
On Full64 `train-000006/yaw_plus`, absolute-only and paired
unbudgeted oracles still have ΔH around 0.97. These cases motivate
separate consistent-field and support-creation mechanisms.

The full receipts contain per-group coherent errors, selected
budgets, exact-match coverage, rank metrics and failure tails.

## Physically recomputed native support

The second experiment reads only path-labelled train/validation
states (214 total) and the two earlier Full64 cost poses. Fields
are synthesized from antenna patterns, path length, polarization
and calibrated material slab reflection. Native complex CIR is
used for reference and omission attribution. The prediction
recomputes the physical field. The first variant evaluates it at
recorded path points. The second re-solves finite specular
intersections on the supplied primitive sequence. This is
conditional on native-discovered static support and does not
perform independent static ray discovery.

| Fold | Path-labelled states | At recorded points CSI / ΔH | Re-solved finite CSI / ΔH | One per geometry key CSI / ΔH |
|---|---:|---|---|---|
| Full64 train | 33 | 4.38e-8 / 2.84e-4 | 7.87e-6 / .003694 | .04939 / .08049 |
| Full64 validation | 1 | 4.29e-8 / — | 3.41e-4 / — | .05012 / — |
| Reduced train | 135 | 2.10e-8 / 9.04e-5 | 6.49e-6 / .005288 | .16645 / .24858 |
| Reduced validation | 45 | 2.64e-8 / .000336 | .002514 / .01022 | .08555 / .21117 |

Full64 training contains 474,412 saved native records and 427,474
unique ordered primitive identities. There are 471,753 distinct
recorded-point keys. One primitive identity can represent different
points and contributions. The one-per-key ablation evaluates its
effect on reproducing the archived native channel. It neither
establishes the physical validity of all native multiplicities nor
justifies hard deduplication. Even with finite native supports,
Full64 train ΔH P95 is 0.304. Its worst case is
`train-000001/yaw_minus`, with native relative action energy
around $1.63\times 10^{-9}$. Reduced training also has a
finite-solve ΔH failure of 239 on `train-000000/yaw_minus`.

## Moving vehicle reflection and material contribution

The reusable actor-support operator maps an archived path's
vehicle object and primitive to a triangle in the corresponding
mesh part's local coordinates. It transforms vertices from the
current actor pose, solves the finite interaction points and
re-evaluates direction, rotations, polarization, path length and
material reflection. Open segments are checked against the
eligible moving mesh. Its dynamic test is distinct from an exhaustive
search of the static city.

| Archived Full64 pose | Vehicle-involved rows | Mixed actor/static | Actor-field NMSE | Whole CSI energy of exact vehicle omission | Affected-link omission P95 |
|---|---:|---:|---:|---:|---:|
| 0.90 s | 29 | 28 | 1.12e-6 | 6.30e-4 | 2.42 |
| 1.20 s | 85 | 85 | 1.90e-6 | 4.04e-4 | 1.98 |

All 29/85 native rows are valid under the same-pose actor operator.
Carrying either pose's actor geometry key set to the other
produced zero finite surviving supports. These poses vary both
actor time and panel action, so this comparison cannot disaggregate
the two causes. Exact omission of native vehicle terms accounts
for 0.00950 of the coupled difference energy. Across Reduced
validation, the same omission is median/P95 0.0151/0.0974 in
absolute CSI and 0.00271/1.03 in action ΔH. Removing independently
reconstructed vehicle waves increases Reduced validation median
finite-solve CSI/ΔH from .00251/.01022 to .01524/.01990. Whole
array energy dilutes high affected-link error. The existing
Full64 training labels contain 56 actor-mixed records in a single
frame and unvarying actor contributions across the 25 supported
paired actions. They cannot support a general dynamic-reflection
training claim.

The field computation uses the original TX/RX patterns, V/V
polarization and material slab coefficients. Its nominal
vehicle parameters match the saved cost configuration. On the
two cost poses, an archived-brick substitution changes about
3.9e-5 and 2.6e-5 of total CSI energy with support and static
materials fixed. Geometry, support identity and material are
separate ablations.

## Why absolute accuracy and actions diverge

Let $e_a=\hat H_a-H_a$, $e_c=\hat H_c-H_c$ and
$D=H_a-H_c$. Then

$$
 \operatorname{NMSE}_{\Delta}=
 \frac{\lVert e_a\rVert^2+\lVert e_c\rVert^2-
 2\operatorname{Re}\langle e_a,e_c\rangle}{\lVert D\rVert^2}.
$$

For the Full64 validation Control/Action pairs the deterministic
budget-eight median error correlation is 0.999987 and the median
Control error energy is 4,731 times true action energy. The
remaining ΔH NMSE is .208 despite zero selected-set switches.
The Full64 training medians are 0.999993 and 45,964, with .508
ΔH NMSE and zero deterministic budget-eight switches. This
rules out attributing baseline error entirely to switching.
The per-action Oracle comparisons separate common transported
fields, switched fields and their coherent cross terms.

The saved learned rankers show a distinct failure. On the Full64
validation group, reusing the Control's budget-eight mask changes
the 100K median ΔH from .24953 to .20508 and 1M from .27676 to
.21463. In two Full64 train groups, the same 1M ablation changes
median ΔH from .59462 to .51273 and median native regret from
2.44e-5 to zero. In one case, at most two switches contribute
1.204 times the true action energy before coherent cross terms.
The controlled ablation transports fields at each new pose and
changes only the mask policy.

A Control-only complex ridge fit with its coefficients held
fixed across actions reduces Full64 validation CSI NMSE to
5.69e-6 while retaining .18216 ΔH NMSE. A joint diagnostic fit
using the native values of all paired states reduces ΔH
NMSE to .05388, with coefficient magnitude P95 of 2,155 and
maximum 3.28e6. The latter span is highly ill conditioned and
exists largely as a mathematical diagnostic. Stable complex
continuation, finite interaction and discovery of new support all
need separate evaluation.

The training proposal scores identities with normalized
per-state targets and a clipped contribution-removal term.
It gates the action term at $10^{-8}$ relative energy.
Six Full64 path-labelled training actions pass the archive
repeat floor but not the paired gate. Only 19 out of 40 total
Full64 training actions meet the energy gate and have path
labels, before checking matches. In Reduced, 180/250 train and
30/50 validation actions remain above the repeat floor without
a labelled bank hit for the paired supervision. An absolute
native-support objective, joint complex ΔH, and direct evaluation
of learned interaction fields address different problems.

## Native reference stability

The existing Reduced same-pose repeated solve and 100k seeds 42/43
agree in CSI. Changing to 200k gives NMSE 0.328128. Raw rows grow
16→26 and unique primitive identities 16→24, preserving all 16
old identities. Newly discovered unmatched rows have normalized
coherent energy .3281282. The shared path shift contributes
3.15e-6 and its coherent cross term is −2.94e-6. The
large difference on this pose comes from discovery. It cannot
certify any paired action or communication target. The native
reference run uses the same geometry and emission of the original
evaluator, with controlled seed and budget changes. Sionna's
technical report describes sample count as a determinant of
valid-path discovery. [Sionna Path Solver](https://nvlabs.github.io/sionna/rt/tech-report/S3.html)

The new preflight verified three frozen groups (two Full64,
one Reduced) and matched times for Control, positive translation and
combined action, with 63 planned solves. The campaign includes
100k same-seed repeat, alternate seeds, and 200k/500k. The analyzer
reports raw complex CSI and ΔH against the archived and highest
completed budgets, path births, persistence, multiplicity, MRT
ordering and regret. Budget 500k has no measured time yet.

```bash
cd ~/project/WiWo-MA
study=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --signal=TERM --kill-after=10s 1860s \
  .venv-full/bin/python scripts/research/nwt_reference_convergence.py run \
  --out "$study/convergence-l40" --max-seconds 1800 --disk-mib 1024 --allocator-mib 30720

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-full/bin/python scripts/research/nwt_reference_convergence.py analyse \
  --from-run "$study/convergence-l40" --out "$study/convergence-l40-analysis.json"
```

Budgets are 30 minutes of worker wall, 1 GiB of output, and
a 30 GiB Dr.Jit allocator watermark. The external timeout bounds
shutdown. Native 100k/200k/500k paired stability remains pending
until the new CUDA receipt is present.
