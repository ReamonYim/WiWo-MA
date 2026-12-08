# 3. Physical wave transport comparison

All predictive comparisons use one offline Control Anchor per group. No action-state path, delay or CSI participates in prediction. Geometry-aware predictors share the same visible scene and actual port poses. Cached specular transport solves the stored finite plane sequences and guards intersections and visibility without global chain enumeration. Spherical transport keeps interaction points at anchor centres and recomputes both endpoint distances and the radiating directions. Dynamic visibility augments spherical transport with direct ray-segment tests against the moving six-part vehicle. Array motion, spread and material enter as coherent operator terms.

## Controlled MA pair

Results are over 18 poses for absolute CSI and over 16 nonzero actions for ΔH. Near-tie preference uses a 1e−4 bit/s/Hz tie threshold under equal-power MRT and first RX port, with choices scored by native CFR.

| Baseline | CSI NMSE mean / median / P95 | ΔH NMSE mean / median / P95 | Pairwise | Regret (bit/s/Hz) | CPU channel median |
|---|---|---|---:|---:|---:|
| B0 Frozen CSI | .228 / .00316 / 1.459 | 1 / 1 / 1 | 50.0% | .0442 | <.01 ms |
| B1 Phase only | 6.65e−5 / 2.23e−7 / 4.92e−4 | .0441 / 4.94e−6 / .185 | 59.0% | .0289 | .9 ms |
| B2 Phase + spreading | 6.41e−5 / 1.55e−7 / 4.92e−4 | .0440 / 2.30e−6 / .184 | 78.6% | .0289 | 1.3 ms |
| B3 Antenna aware | 5.13e−7 / 5.14e−9 / 3.62e−6 | 2.69e−5 / 1.78e−6 / 1.74e−4 | 97.2% | 0 | ~23 ms |
| B4 Cached specular | 1.64e−10 / 1.35e−10 / 3.00e−10 | 2.51e−5 / 2.54e−8 / 1.71e−4 | 100% | 0 | ~19 ms |
| B5 Spherical modes | 1.05e−7 / 1.32e−9 / 7.44e−7 | 2.53e−5 / 3.93e−7 / 1.71e−4 | 96.2% | 0 | ~24 ms |
| B6 + Dynamic visibility | 1.05e−7 / 1.32e−9 / 7.44e−7 | 2.53e−5 / 3.93e−7 / 1.71e−4 | 96.2% | 0 | ~23 ms |

B6 has no dynamic occluder to act on in this benchmark. B4 selected the original best (+3° yaw); B3, B5 and B6 also selected it. The B4 P95 of gain error is approximately 1.0e−5 dB. Its P95 across the per-state P95 of induced phase error is approximately 5.4e−5 rad. Per-port/UE distributions and action selection raw scores are in `ma-analysis.json`. P95 error still matters because the smallest useful yaw effect is orders of magnitude below the absolute channel energy.

## Dynamic Town02 groups

The time sweep freezes the 0 s nominal anchor. The 0.45 s micro group separately freezes the nominal 0.45 s anchor. B6's ΔH NMSE is **9.67e−5** on shadow entry and approximately **1.0** on recovery. Its absolute CSI NMSE is **0.228** and **0.118** at the same two timestamps. Blockage accounts for most coherent change when entering shadow, yet the remaining absolute error there is meaningful due to the small NLOS signal. At recovery the original anchor lacks 15 newly observed copies of existing road chains; the visibility gate has nothing to re-enable for those entries.

For the blocked same-time micro group, B6 scores **8.01e−5** and **3.08e−5** for the two ±0.5 mm ΔH values. Both Town02 yaw effects are on the order of 1e−15 and excluded using a 1e−12 relative arithmetic guard; the city's native repeat floor has not been measured. The Town02 cache consolidates coincident primitive chains and may therefore disagree even at its anchor with the raw solver's coherent multiplicity. A geometry-stage numerical sensitivity test must determine which apparent extra paths should be treated as physical support. No global city fidelity or multiuser action-rank result follows from this single spatial link.

CPU figures include geometry and synthesis for each query on the controlled bank and exclude full mechanism progression and offline compilation. Original legal replay of the full 2.4 s analysis branch took roughly 0.49 s per state in this CPU run. Warm per-state SDK timing and controlled CPU transport timings have a different resource scope. A matched-quality full candidate benchmark and native fallback rate are needed before reporting an end-to-end acceleration.
