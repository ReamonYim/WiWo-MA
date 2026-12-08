# Preliminary results

**The controlled Pilot confirms the execution and value of the physical wave operators. It does not establish a neural advantage or an RT replacement.** The comparison uses 354 states from a third-order finite image-method reference with shared material/wave formulas. It contains 30 held-out groups, each with six legal candidates. The independent Sionna CPU comparisons and Town02 native supervision remain **Unknown** pending an available LLVM or CUDA runtime.

| Model | Parameters | Complex NMSE median | Action ΔH NMSE median | Best-candidate match | Pairwise preference | Channel CPU ms median | Training s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct CSI MLP | 5,048 | 1.00 | 1.00 | 13.3% | 44.1% | 28.23 | 0.69 |
| Geometry direct MLP, no wave synthesis | 5,072 | 1.01 | 1.00 | 6.7% | 37.6% | 28.23 | 0.87 |
| Analytic LOS + first reflection | 0 | 1.61e-3 | 1.36e-3 | 66.7% | 86.2% | 9.32 | — |
| AC-NES B1 | 5,042 | 5.97e-9 | 1.04e-8 | 100% | 99.6% | 28.63 | 3.08 |
| Local surface correction | 5,042 | 9.22e-4 | 7.31e-4 | 73.3% | 88.4% | 28.70 | 3.15 |
| B1 without analytic LOS | 5,042 | 9.38e-1 | 9.47e-1 | 53.3% | 74.8% | 28.74 | 3.07 |
| B1 with constant material | 5,042 | 4.51e-3 | 3.26e-3 | 76.7% | 87.5% | 28.83 | 3.23 |
| B1 without explicit pattern rotation | 5,042 | 2.10e-4 | 4.45e-3 | 63.3% | 79.1% | 28.54 | 3.16 |
| B1 without paired loss | 5,042 | 5.67e-9 | 9.93e-9 | 100% | 99.6% | 28.43 | 3.13 |
| Fixed analytic two bounces | 0 | 6.96e-16 | 1.07e-12 | 100% | 99.6% | 27.85 | — |

All trainable rows use the same states, one seed, 24 epochs and comparable parameter counts. The direct rows run the shared geometry pass in the benchmark. A reduced direct-only feature path could improve their latency. The surface row uses a local interaction MLP and has limited scope compared with a separate surface-wave grid or graph.

**What explains the very small errors.** The fixed two-bounce result is near the complex64 label quantization scale. Higher-order paths do not provide a meaningful residual in this particular Pilot. The learned B1 recovers most of the second-order wave basis, which was computed from geometry with the same propagation convention as the target. The two-bounce control is both better and slightly quicker. The paired loss has no measured advantage in this run. The material and pattern-rotation ablations show sensitivity even in this simple controlled scene. The direct heads produced ΔH errors near the zero-effect baseline of 1. They did not recover the actions despite having similar parameter counts.

**Small actions.** The median true relative energy of the mm translations was 2.12e-3, and the small rotations reached 1.48e-6. B1's median ΔH NMSE was 3.24e-9 and 1.60e-8 on those categories, respectively. The unseen-action family had median ΔH NMSE of 2.71e-7. Joint actions reached 9.63e-9. Rotation effects near the historical 1e-8 level remain unvalidated against native RT. The companion JSON contains signed ΔH direction, phase errors, gain, delay-domain error, per-port statistics, and separate split tables. The mechanics tests verified reverse motion/CSI restoration at matching fixed geometry and a geometric LOS switch on an observed actor change.

Three of 150 held-out actions changed geometric LOS, affecting 12 polarized links. All 12 were transitions into blockage. At a tenfold power deficit relative to the sum of individual candidate powers, the destructive-interference subset contained 2,127 tones. Its B1 action-difference NMSE had a median of 5.29e-7 and a 95th percentile of 0.0343 over 332 link/action comparisons with nonzero effects. This is a materially harder subset than the pooled result. LOS recovery was exercised in the actor-observation unit test.

**Decision.** The oracle choice ranks six legal candidates at the same physical time using the corresponding labels. The score uses equal-power MRT and the first valid RX port at each UE. The selected action is scored with reference CSI, and regret is measured in bits/s/Hz within this action set. Median and p95 sum-rate regret were 0.0301 and 0.112 for the direct MLP. Both were zero for B1 on these 30 groups. Absolute rates, differences near ties and performance with limited observations should be checked under native oracle evaluation before use in planning.

**Cost.** The 4,283,855-byte HDF5 took 166.5 s to generate, including legal mechanics. The median reference propagation was 173.35 ms, its p95 was 182.57 ms and the median mechanical preparation was 302.09 ms per candidate. Training-feature preparation was 10.78 s for the initial comparison, with ~504 MiB process peak RSS across ablations. B1 channel inference was 28.63 ms median and 33.67 ms p95 over ten warmed CPU queries. This includes the geometry pass, complex basis, network and assembly. The ratio of 6.05× compares against exhaustive image enumeration on the same host, not Sionna. Mechanics adds its own work and dominates end-to-end action-rollout latency in this implementation. No GPU memory or Sionna speedup was measured.

Town02 used the real strict map and returned shape `[40,1,64,64]` from the first-order physical operator. Cold initialization was 34.29 s and two channel queries were 570.62 and 568.42 ms. Geometry accounted for roughly 98% of each query. This establishes a geometry and array interoperability result, with urban CSI accuracy and multi-candidate throughput still **Unknown**.

The saved joint-split rollout queried all six legal candidate actions in 0.257–0.385 s per branch including mechanics. The chosen branch advanced from 0.8 to 1.0 s, with zero regret against the controlled reference on that candidate set.

Private artifacts in `artifacts/neural_sim/` include `pilot-image-v1-corrected.h5`, `image-study-v1/` checkpoints and learning histories, `fixed-depth2-v1/`, `combined-results.json`, `rollout.json` and the two CPU validation logs. The reproducible source config and commands are in [Implementation](04-implementation.md).
