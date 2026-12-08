# Full64 modal aperture, capacity and moving-Actor experiments

The experiments use the frozen Full64 development folds, the existing finite-field packets and two original moving-Actor cost cases. They leave the 504-state release, certified CIR, previous weights and final test fold in place. The earlier L40 receipt records 1.07852 s for the data-driven replay and 0.07576 s for the physical replay, with physical CSI/ΔH maximum absolute errors of 3.58e-12/6.23e-13. Peak allocated/reserved memory was 121,918,464/155,189,248 bytes. Those single replays used a different measurement scope, so they are retained as numerical evidence. [Prior L40 receipt](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/trusted-wave-operator/spatial-replay-l40-gpu1/trained.json)

## Structure and training

Every output has 16 panels, 64 true TX ports, 40 users and 64 subcarriers. The direct field and first order always use the full aperture. For second and third order, one to four actual ports per panel perform finite geometric solves. Candidate modes detected at one real port can transfer within its panel. A destination can also accept an identity from a nearest neighboring panel within 1 m. A cross-panel proposal must pass exact stationary finite-triangle and open-leg visibility checks at the destination before contributing. Local seed identities take precedence when a destination has both kinds of evidence. Four ports per panel reproduce the full geometry path without a learned correction.

The neural closure shares one state across ordered bounces, using \(h_{j+1} = h_j[1+0.25\tanh(Bb_j)] + 0.5\tanh(Ab_j)\) elementwise. \(b_j\) contains material, incidence, normal and propagation-direction operands. The recurrence is masked by the physical bounce order. A context block runs once per receiver and state, aggregating observed complex seed-field magnitudes and coherent-to-incoherent ratios over all panels. The closure contributes a continuous gain and a bounded path-length correction. Propagation uses actual Jones projections, measured port rotations, the finite path distance, absolute passband phase and coherent addition. The same-capacity data ablation uses the same candidate identities, feature budget and optimizer; its inter-port field transfer uses learned complex reweighting of seed spectra. It receives no deterministic target-port phase or Jones transfer at output.

Twelve input packs (four development groups × three aperture choices) supervised six epochs with an equal CSI and action ΔH loss. All labels come from finite geometric fields. The raw native CIR and independent certificates remain separate from training. The held validation geometry is the denser 8192-ray packet, while the CPU live sweep uses 2048-ray geometry for all timed branches. The cross-panel transfer recovers **398/60/12** additional strict dense identities on 1/2/3 ports. Recall at unsampled ports becomes **94.20%/98.68%/99.05%**, compared with **91.87%/98.15%/98.84%** for only intra-panel proposals. Candidate banks also contain extra local modes absent from the dense packet. Thus support recall and field accuracy are distinct.

## Capacity and accuracy

Two-port median results on the same held Full64 validation group follow. Phase is the median across per-state P95 values. Regret in the frozen 100K development action group is zero for all listed methods. Those results do not resolve generalization or decision differences across independent trajectories.

| Method | Full CSI NMSE vs finite field | Action ΔH NMSE vs finite field | Phase P95, rad | Raw 100K CSI / ΔH |
| --- | ---: | ---: | ---: | ---: |
| Spatial interpolation | .002295 | .013956 | 1.32329 | .10811 / .41954 |
| Modal SVD | .000730 | .009222 | .16998 | .10998 / .42726 |
| Modal ridge | .000698 | .008541 | .16688 | .10988 / .42510 |
| Deterministic local Jones | .000555 | .003224 | .06246 | .11000 / .42259 |
| Deterministic cross-panel Jones | .000563 | .003224 | .06463 | .11001 / .42259 |
| Data-driven closure, 1,154 | .004204 | .109068 | 1.31795 | .10805 / .38892 |
| Physical closure, 1,154 | .000448 | .003202 | .13236 | .10928 / .41730 |
| Physical closure, 10,514 | .000447 | .003161 | .11859 | .10935 / .41516 |
| Physical closure, 99,538 | .000461 | .003021 | .11714 | .10928 / .41346 |
| Physical closure, 1,002,314 | .000461 | .003065 | .11827 | .10921 / .41231 |
| Complete finite field | 0 | 0 | 0 | .10937 / .41703 |
| Archived deterministic fast retrieval | — | — | — | .05090 / .20787 |

The raw solver is the measurement reference for its own 100K labels. The archived high-budget agreement remains a separate diagnostic. The capacity sweep does not give a monotone benefit. At two ports the previous 706-parameter model achieved .00164 finite-field ΔH, under its earlier per-panel, aperture-specific training protocol. At one port the new physical closure reaches .00297 while unlearned cross-panel transfer reaches .00271. At three ports the small model improves absolute error from .000319 to .000236 and worsens ΔH from .00131 to .00156. Phase tails worsen relative to Jones alone across all tested closure sizes. The physical closure substantially improves the finite-field fit over the matched data-only ablation. The data-only ablation has smaller raw ΔH here despite its weaker finite-field fit. The stronger evidence for operational benefit comes from geometric support reuse, with no demonstrated raw-native win over fast retrieval.

The Torch CPU timing protocol uses three warmups and seven synchronized measurements. Median two-port network times are **5.96, 6.22, 6.65 and 10.33 ms** across the four capacity levels. Resident modal field time is **87.73, 85.12, 87.19 and 90.43 ms**. These times cover a full six-state prepared packet and exclude geometry and mechanics. The L40 entry point separately records H2D, network-only, resident field and field-with-D2H samples, checks CPU parity and records both memory peaks. New GPU results are pending.

## Dynamic support and data

The controlled experiment changes the vehicle from its archived 0.90 s pose to its archived 1.20 s pose while holding TX, RX and the rest of the scene fixed. The local updater caches static candidate planes, adds posed Actor-directed probes, then recomputes all current visibility legs. The optional composition inserts an observed Actor surface into cached first- or second-order static words. Every candidate still needs exact finite support, geometric stationarity and current visibility.

| Mode discovery | Matched births of 566 | Matched Actor births of 495 | Matched removals of 666 | ΔH NMSE vs fresh geometry | Second-pose seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full fresh geometry, reference | 566 | 495 | 666 | 0 | 6.028 |
| Static cache and live visibility | 71 | 0 | 267 | .601 | .714 |
| Static cache and Actor probes | 292 | 221 | 538 | .451 | 2.119 |
| Adding cross-order composition | 292 | 221 | 538 | .451 | 2.232 |

All four paths handle the **141 lost LOS identities**. The extra cross-order composition contributes no new admitted identity in this pair, despite generating 860 suggestions. Local probes give some geometrically certified new modes and skip most rebuilding, while large raw path changes remain uncertain. Both actual archived cost poses also have raw absolute checks. With local composition their CSI NMSEs are .08543 and .08462, compared with .08288 and .09012 from fresh geometry. This is a geometry-reference recall result. It does not measure absolute real-world detection of reflection births.

A continuous pose replay used the original Actor track at six 60 ms intervals from 0.90 to 1.20 s with identical TX and RX. The recorded track matches both archived Actor poses exactly. The first field took 6.032 s; the next five took 2.095–2.146 s while recomputing visibility and reusing static geometry. This is a controlled pose-only replay with no new native labels at the intermediate poses.

The existing Full64 training release has 48 states across eight intervention groups. Each group holds a single Actor timestamp over its six actions. Only the one path-labeled frame of train-000004 carries any native Actor rows (56 raw rows). The frozen validation trajectory group has one path-labeled frame and zero Actor rows. These are insufficient labels for a learned temporal birth/death gate. The measured dynamic improvement is attributable to explicit local geometry, new candidate generation and visibility updates. A proposed **144-state developmental pilot** uses eight tracks, six paired moments covering entry, deep blockage, reflection birth and recovery, and three legal mechanical arms. Whole route splits are 4/2/2. The raw 100K configuration stays fixed and certificates independently supervise Actor contact, visibility, support transitions and action deltas. Actor-present/clear-leg twins can be constructed in the CPU geometric oracle before selecting native captures. Train a proposal confidence head only after these positive and negative transitions exist. The pilot is recorded as unsubmitted.

## Complete simulator timing

The CPU benchmark keeps all mechanical constraints, including up to four independent commanded panels and combined translation/yaw. It reuses the common mechanical prefix. The two-port physical closure and full finite solver share the same static/Actor discovery provider. Action batches are processed in blocks of 32 for bounded memory while all 64 TX outputs are emitted. Each branch total combines measured history, legal mechanics, discovery and that branch's field stages. Accuracy and MRT scoring take place after the timed field.

| Legal actions | Full finite seconds | Neural seconds | Unlearned Jones seconds | SVD seconds | Neural ΔH NMSE vs full finite |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.306 | 7.210 | 7.207 | 7.198 | — |
| 8 | 3.573 | 3.553 | 3.529 | 3.506 | .002257 |
| 32 | 7.355 | 7.512 | 7.453 | 7.362 | .003546 |
| 128 | 24.047 | 24.721 | 24.492 | 24.183 | .003063 |

The cold mesh build is 36.23 s and the initial discovery/LOS pass is 4.48 s, reported separately. In the six-state warm sweep, geometry plus output is .654/.713/.774/.756 s for 1/2/3/4 ports; the three-port model is already slower than full. At 128 actions mechanics takes 13.20 s, CSI NMSE to full finite is 1.934e-4, the per-state phase-P95 tail is .0811 rad and dense-reference MRT regret is 2.25e-6 bit/s/Hz. None of those live actions has newly solved native RT labels.

The archived warm 100K native L40 Full64 median is 11.98 s per state. It is a distinct solver, hardware and quality scope. The archived fast deterministic retrieval reference is scored on the same frozen raw validation states but has no measured wall-time axis for this new joint-action bank.

One additional physical optimization shares angular operands across destinations with the same RX and Actor geometry, seed identity and full target pose. It reduces 125,952 evaluations to 20,376 at 128 actions. The directly compared warm fields agree exactly. On six paired states the modal transport stage becomes .0741 s from .0887 s. Geometry, packing and mechanics still dominate; the current implementation is slower than complete finite geometry at large action counts. An operational speed claim requires improvement in those measured end-to-end costs, preservation of phase tails and better independent dynamic support. The next experiment should test learned visibility/support confidence at equal finite checks and use cross-panel proposals selectively, before raising network capacity or state count.

The targeted CPU suite passed 27 tests. All raw data and native receipts retain their original hashes.
