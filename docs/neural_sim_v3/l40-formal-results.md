# Full64 L40 execution and frozen model comparison

## Verified execution

The final and intermediate independent-test records agree exactly.
All four legal-action receipts agree with the final run, cover
distinct actual TX states and record the expected number of worker
calls. The progress log contains the three groups of six states and
the final result path. All four inference weight digests match.
The test groups are retrospective evidence. They are excluded from
method development below.

| Legal Full64 actions | CUDA warm wall (s) | Actions/s | CSI query median (s) | Mechanics median (s) | Same-weight CPU wall (s) | CPU/CUDA wall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.785 | 1.274 | 0.439 | 0.340 | 1.142 | 1.46× |
| 8 | 5.805 | 1.378 | 0.395 | 0.326 | 8.833 | 1.52× |
| 32 | 23.147 | 1.382 | 0.393 | 0.326 | 36.005 | 1.56× |
| 128 | 92.551 | 1.383 | 0.394 | 0.326 | 143.285 | 1.55× |

The run spent 38.10 s in the independent test and 237.11 s in the
entire finish campaign. Warm batches exclude the 1.556 s of shared
mechanical pre-roll, scene loading and model setup. The 128-action
batch made 32 score calls and 32 fused wave calls. The models run with
the original complex128 propagation contract.

| Operation per action | One action | 128-action batch |
|---|---:|---:|
| CPU candidate lookup and features, median | 14.54 ms | 13.51 ms |
| CPU geometry including visibility, median | 308.63 ms | 301.20 ms |
| Intersections, inside geometry | 24.87 ms | 23.74 ms |
| Visibility, inside geometry | 271.86 ms | 266.92 ms |
| GPU neural scorer, device events | 27.34 ms | 25.53 ms |
| GPU wave and coherent accumulation, device events | 12.37 ms | 2.41 ms |
| H2D total, score plus wave | 3.484 ms | 1.835 ms |
| D2H total, score plus wave | 0.345 ms | 0.322 ms |
| Explicit CUDA synchronization wall, score plus wave | 26.78 ms | 25.73 ms |
| Worker round-trip overhead, score plus wave | 61.86 ms | 40.10 ms |
| Cumulative peak allocated / reserved | 0.359 / 0.457 GiB | 1.293 / 1.688 GiB |

Device timings are means across the actions. They are separate from
host medians. Synchronization waits on queued device work and
overlaps its event timings. CPU process time can include several
threads. The 128-action host process used 164.35 CPU seconds and the
tensor process used 6.64 CPU seconds. The 128-action result takes
0.723 s/branch. Mechanical and geometry medians sum to 0.627 s.
With kernels and transfers optimized away, this measured host work
would still limit throughput to roughly 1.6 actions/s per sequential
environment. At 1.38 actions/s, a million serial interactions would
take about 8.4 days.

## Performance comparisons

- **Implementation speed at equal model and geometry.** The prior
  same-state comparison with archived 100K weights was 21.562 s
  for the original CPU proxy and 0.544 s for the accelerated CPU
  proxy. That 39.6× compares identical selected supports.
- **CUDA deployment speed at equal weights.** The Full64 1M legal
  batches use the same board action protocol and saved L40 weights.
  CUDA gave 1.46–1.56× over the repaired CPU tensor worker. The
  archived 1M training receipts independently give 176.09 s CPU
  and 30.29 s L40 for the 12 training epochs, or about 5.81× for that
  training scope.
- **Reference RT latency.** The archived Full64 native warm
  CSI-only solver takes 11.50–12.02 s per state, with the frozen
  100k-ray policy. The CUDA proxy query is 0.439 s for the first
  legal branch. Those measurements use different states and accuracy.
  They are useful for cost planning with no equal-fidelity native RT
  speedup established.

## CPU/CUDA parity

The CPU re-evaluation used the exact same L40 weights and 18 frozen
test states. Across all eight methods it has the same saved support
counts/recall, selected actions and native regret. The maximum
absolute differences between paired per-state **metrics** are
3.41e-15 in CSI NMSE, 2.73e-11 in action ΔH NMSE and 4.06e-11 rad
in phase P95. The finish receipts store no predicted complex tensors,
so they establish paired metric and decision consistency. The
separate [complex-field regression](cuda-wave-recovery.md) has the
command that computes elementwise tensor parity on L40.

## All formal methods

Each cell reports mean / median / P95 in that order. Phase is the
aggregate of each state's P95 over its valid element mask, in
radians. Preference is aggregated over groups with resolvable
preference comparisons. Top-1 counts decisions within the native
tolerance of $10^{-4}$ bit/s/Hz. Regret is in bit/s/Hz.
Both series use 8 support slots/link for budgeted methods. The
Full64 query timing per method is a separate three-pose warm CPU
measurement with the same L40 weights. CUDA full-step timings above
are for the 1M Proposal. Reduced query timings come from the archived
CPU test evaluator. Its separate live 100K CPU throughput for
1/8/32/128 actions is 13.4/20.0/21.0/20.7 actions/s.

### Full64, 3 groups and 18 states

| Method | CSI NMSE | Action ΔH NMSE | Phase P95 | Pairwise | Regret | Warm CPU query (s) | Top-1 |
|---|---|---|---|---|---|---|---:|
| Single Anchor | .04966/.04966/.04967 | .470/.442/.919 | 2.642/2.642/2.642 | 1/1/1 | 6.99e-6/0/1.89e-5 | .524/.524/.526 | 3/3 |
| Nearest two | .04966/.04966/.04967 | .470/.444/.919 | 2.642/2.642/2.642 | 1/1/1 | 6.99e-6/0/1.89e-5 | .517/.522/.522 | 3/3 |
| Deterministic Union | .05038/.05038/.05039 | .473/.450/.919 | 2.650/2.650/2.650 | 1/1/1 | 6.99e-6/0/1.89e-5 | .536/.538/.540 | 3/3 |
| Budgeted Deterministic | .05026/.05026/.05027 | .474/.449/.919 | 2.649/2.649/2.650 | 1/1/1 | 6.99e-6/0/1.89e-5 | .412/.412/.416 | 3/3 |
| Proposal 100K | .05021/.05026/.05033 | .952/.789/3.093 | 2.648/2.648/2.650 | 1/1/1 | 6.99e-6/0/1.89e-5 | .510/.511/.512 | 3/3 |
| Proposal 1M | .05027/.05027/.05027 | .573/.790/1.048 | 2.649/2.649/2.649 | .50/.50/.95 | 1.85e-4/2.10e-5/4.82e-4 | .777/.774/.782 | 2/3 |
| Direct CSI 100K | .662/.665/.667 | 1.980/2.122/2.819 | 2.957/2.957/2.957 | 1/1/1 | 2.00e-5/0/5.41e-5 | .034/.034/.037 | 3/3 |
| Direct CSI 1M | .219/.224/.226 | 14.26/13.96/28.79 | 2.892/2.895/2.896 | 1/1/1 | 2.23e-6/0/6.01e-6 | .081/.076/.091 | 3/3 |

In Full64 `test-000000`, the 1M selector chose `yaw_plus` instead
of native `combined`, with regret 5.34e-4. Proposal 100K's action
tail reaches P95 3.093 even when ordinary CSI NMSE is almost
unchanged. The worst Direct 1M action has ΔH NMSE 30.48.
The small communication differences in this fold explain why
near-best rate decisions can coexist with poor complex-channel
accuracy. Median per-state P95 action-phase error is 0.246/0.248/
0.251 milliradians for deterministic/100K/1M at budget 8.

### Reduced, 12 groups and 72 states

| Method | CSI NMSE | Action ΔH NMSE | Phase P95 | Pairwise | Regret | Warm CPU query (s) | Top-1 |
|---|---|---|---|---|---|---|---:|
| Single Anchor | .829/1/1.025 | .862/1/1.020 | 1.298/1.365/1.975 | .583/.50/.89 | .0290/.00375/.128 | .0307/.0305/.0434 | 1/12 |
| Nearest two | .829/1/1.025 | .862/1/1.020 | 1.298/1.365/1.975 | .583/.50/.89 | .0290/.00375/.128 | .0517/.0515/.0646 | 1/12 |
| Deterministic Union | .751/.998/1.025 | .836/1/1.020 | 1.166/1.060/1.974 | .569/.50/.89 | .0331/.00375/.128 | .414/.412/.422 | 1/12 |
| Budgeted Deterministic | .751/.998/1.025 | .836/1/1.020 | 1.166/1.060/1.974 | .569/.50/.89 | .0331/.00375/.128 | .329/.327/.339 | 1/12 |
| Proposal 100K | .751/.998/1.025 | .836/1/1.020 | 1.166/1.060/1.974 | .569/.50/.89 | .0331/.00375/.128 | .346/.344/.356 | 1/12 |
| Proposal 1M | .751/.998/1.025 | .836/1/1.020 | 1.166/1.060/1.974 | .569/.50/.89 | .0331/.00375/.128 | .424/.424/.433 | 1/12 |
| Direct CSI 100K | 7.207/1.197/34.57 | 3.189/1.001/9.195 | 2.641/2.786/2.999 | .560/.667/.89 | .0257/.00266/.125 | .000248/.000242/.000269 | 3/12 |
| Direct CSI 1M | 4.568/1.012/18.90 | 4.337/1.002/10.94 | 2.600/2.637/3.035 | .584/.633/1 | .0147/.00527/.0611 | .001256/.001244/.001273 | 4/12 |

In Reduced `test-000000`, deterministic and proposal selectors
both incur 0.1552 bit/s/Hz regret. In `test-000009`, Direct 1M
has 52.47 action ΔH NMSE on `negative`. The JSON includes each
model's worst CSI, ΔH, phase, action phase and native-decision case.
Saved decisions allow pairwise and tolerance-top-1 ranking checks.
The receipt omits individual predicted rate arrays, so a separate
rank correlation cannot be recovered.
