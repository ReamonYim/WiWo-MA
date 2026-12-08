# 4. Native RT training and model comparison

**Native dataset inventory | 0 calibration states, 0 Town02 states, 0 training states.** There is no native-trained V2 checkpoint. The local models and all numbers below use the frozen V1 shared-formula image-method reference. The V1 dataset and result files were preserved byte for byte. `fit` rejects image-method provenance unless the caller explicitly requests a controlled engineering comparison.

## Data and protocol

The reference contains 354 states in 59 independent groups. We fit on 24 groups, selected hyperparameters on 5 and scored 30 untouched-by-fit groups with 180 CSI states and 150 action–control pairs. The held-out groups cover actions, poses, UE regions, trajectories, blockage and joint actions. This is the existing V1 test split, so it does not serve as an untouched future paper test after influencing architecture selection. We used seeds 117, 211 and 347 for the patch draws and Fourier MLP initializations. The compact interaction is fitted by complex ridge regression with per-state and action-pair rows. The ridge penalty is selected on group validation. The direct neural comparator uses Fourier-encoded geometry, state and direction features, target normalization, and two width-128 hidden layers. `engineering-material/results.json` records error distributions by held-out setting, per-UE and per-port summaries, normalized correlation, and error in the action-induced phase difference on supported samples.

The separate native controlled-scene config uses seed 1009, 77 independent groups, 462 total states and grouped holds for each intervention class. Its first run must follow the native runtime gate and a ray-budget check. It inherits the grouped V1 writer and stores complex CSI, valid ports, actual states, timing, actions and path summaries with explicit Sionna provenance. The Town02 gate is a distinct bounded diagnostic. A larger dynamic-city dataset, depth/budget convergence for collection, and its independent trajectory split remain pending. Retain the records of rejected or noise-limited actions when generating real labels.

## Measured comparison on the frozen image-method reference

| Model | Complex CSI NMSE median | ΔH NMSE median | ΔH P95 | Best-action within 10⁻⁴ bit/s/Hz |
|---|---:|---:|---:|---:|
| Fixed two-bounce physics, frozen V1 | 6.96e−16 | 1.07e−12 | See frozen result | 100% |
| Four fixed plane chains cached from training geometry | 7.20e−16 | 1.07e−12 | 0.00639 | 96.7% |
| AC-NES V1, frozen | 5.97e−9 | 1.04e−8 | 0.0343 on the strong-cancellation group | 100% |
| Analytical LOS | 0.07026 | 0.05168 | 1.000 | 33.3% |
| V2-A, three seeds | 0.06966–0.07075 | 0.05169–0.05346 | 1.003–1.151 | 26.7–50.0% |
| Fourier direct MLP, three seeds | 1.041–1.063 | 1.005–1.010 | 3.290–3.571 | 23.3–26.7% |
| Fixed same-site area quadrature, seed 117 | 164.07 | 134.78 | 50,904 | 3.3% |

Ranking uses the reference channels for the proxy-selected actions over the same legal candidate sets. The per-group report retains absolute regret, regret normalized by the candidate range, all near ties at the stated threshold and pairwise preference on distinguishable choices. The finite-plane cache has 95.6% pairwise preference and mean absolute regret 3.54e−4 bit/s/Hz. Its CSI P95 remains 0.1523, so the large median benefit does not cover every case. See the previous [V1 results](../neural_sim/05-results.md) for the separate legacy Direct CSI MLP, geometry-aware direct, one-reflection, and other V1 rows. The V1 result columns carry their original evaluation protocol. V2 comparisons and the finite-plane cache share the V2 threshold and protocol.

The learned site response corrects an ill-scaled area quadrature, but the fixed-plane cache is the stronger deterministic comparison. The learned model has approximately the same absolute error as LOS, with no consistent ΔH improvement. Its gaps relative to the cache are material for both CSI and candidate choice. The relative-error statistics do not establish native accuracy, micro-motion resolution, or behavior at a newly calibrated carrier. Finite fixed sites can miss a whole family of moving specular points even if the model fits the aggregate background.

The Fourier MLP has 29,344 parameters. For V2-A, the action-induced phase-error P95 ranges from 0.0592 to 0.3287 rad across seeds. This statistic covers entries with usable reference amplitude and nonzero proxy amplitude at both poses. The relative ΔH NMSE median on held-out joint actions is 0.0512–0.0541. Neither measurement resolves the native solver’s sensitivity to ±0.5 mm or ±0.05°.

## Ablations

| Variant relative to seed-117 V2-A | Complex median | ΔH median | ΔH P95 |
|---|---:|---:|---:|
| Full V2-A | 0.06966 | 0.05346 | 1.151 |
| Without action-paired fitting | 0.06983 | 0.05253 | 1.046 |
| Without the known TE/TM site response, refitted | 0.06967 | 0.05343 | 1.158 |
| Without direction/polarization updates due to explicit rotation at inference | 0.06965 | 0.07137 | 1.028 |
| Without dynamic visibility at inference | 1.87560 | 0.59387 | 765.55 |

Dynamic visibility and the updated antenna frame contribute to this engineered scene. The site material term and paired supervision do not yield a reliable gain here. Disabling exact endpoint factor reuse is covered by the latency benchmark with unchanged channel math. The direct Fourier baseline is an architecture comparison without physical propagation. It is not a matched same-parameter removal experiment. Low-rank, dense inter-site, actor-radiation and multi-capacity learning curves are pending an independent, useful native label set.
