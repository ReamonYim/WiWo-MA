# 6. Final architecture proposal

**Use explicit Physical Wave Transport with an event-conditioned path proposal.** Treat the learned proposal as optional until native validation shows it improves support retrieval over a deterministic training-anchor union. This prioritizes the Innovation direction for static path birth, recovery and reactivation. Wave Evolution is conditional on finding stable errors left by exact known operators. A scene-wide neural operator requires further evidence against the local representation.

## Executable forward model

Let the exact mechanics give the new rigid state `s' = F_mech(s,a)`, including each world TX/RX port, antenna frame and actor transform. Each support key stores an ordered sequence of finite patches or actor-local supports, a provenance ID and its cached anchor information. The online operator solves only selected words. It evaluates the direction of each segment, total path length `L_m`, real material slab response, transmitter and receiver patterns in their rotated frames, Jones coupling and exact scene/actor visibility. For a valid word and tone offset `ν`, the model sums

```text
T_m(s', ν) = V_m(s') [c / (4π f_c L_m)]
             · e_R(s')^T [J_m,K(s') … J_m,1(s')] e_T(s')
             · exp[−i 2π (f_c + ν) L_m / c]
H(s', ν)  = Σ over deterministic cache and admitted proposals T_m(s', ν).
```

Use the carrier once. For a retained anchor CIR coefficient that already includes carrier phase, use its anchored form

```text
T_m^anchor(s', ν) = a_m(s_anchor) · R_m(s', s_anchor)
                   · exp[−i 2π f_c (L_m' − L_m_anchor)/c]
                   · exp[−i 2π ν (τ_m_anchor + (L_m' − L_m_anchor)/c)].
```

Here `R_m` is a geometry, spreading and polarimetric update. Use field vectors or matrix increments near polarization nulls; scalar division is unstable there. LOS is the zero-interaction word. A learned score may propose a word, but its contribution is zero when the physical visibility or finite-patch test fails. Fully out-of-cache supports would require explicit trained event evidence and the same forward constraints. A geometry-aware support union can include paths absent from the current anchor.

| Module | Input | Output and responsibility |
|---|---|---|
| Validated branch | Current state and legal commands | Actual port positions, antenna frames, observation time, actor transforms. Mechanical controller enforces its original collision, workspace and rate limits. |
| Offline support compiler | Training controls only, finite geometry, verified SDK paths | Compact surface identities, reusable paths and visibility evidence by scene region and angle; support validity and multi-path duplication flags. |
| Deterministic retrieval and continuation | Current physical state, nearest valid training anchors, shared context | Cached words and physical candidate sets, with BVH and actor tests; entire control/action bank shares the same anchor set. |
| Optional event-conditioned proposal | Occluder entry/exiting geometry, uncertainty, local support descriptors, coarse angular discovery ledger | Ranking over omitted physical supports and an explicit fallback confidence. No direct dense CSI output. |
| Coherent synthesizer | Surviving exact geometry, material tensors and pattern/polar Jones operators | Unnormalized complex CFR, path support diagnostics and per-user confidence for downstream decisions. |

B4 improves on V1's original strategy by avoiding repeated discovery of known specular topology. The physical field updates path positions and polarization, unlike V2-A's independent fixed nodes. B6 preserves support under changing visibility, but it cannot resurrect a path that was absent from all available training anchors. That is the specific failure targeted by the proposal. No neural operating point is established.

## Fair experiment and throughput

Compare equal offline SDK calls and identical action banks across Direct CSI Neural, anchor-only B3/B4/B5/B6, deterministic path union, and deterministic union plus learned proposal. Ablate geometric gates, angle/material math, polarized updates, event feature policy, and proposal budgets. Measure recall of repeat-stable high-coherent-impact words, calibrated fallback rate, and native regret with a fixed split. Optimize mechanics by sharing the pre-command snapshot and deterministic trajectories across branches while retaining intermediate constraint checks; cache scene BVH and exact same pose opportunities, reuse TX/RX terms across endpoints, and batch GPU complex geometry algebra. MA measured roughly 0.49 s CPU per full legacy 2.4 s branch. City witness geometry update was already more expensive than native trace plus TX setup at the median. Both are bottleneck candidates. Compare complete-cost quality-matched steps before deciding the World Model architecture.
