# Trusted finite references and learned spatial transport

The 504 archived native states and all original CIR slots remain the engineering data release. This study consumes existing development archives, builds separate certificates and trains a spatial operator on four Full64 training geometry packets. The final test fold remains unopened.

## Reference tiers

1. **Raw engineering reference.** Keep CSI, individual CIR slots, physical snapshot, ordered interaction data, seed, ray count, effective TX execution width and receipt hashes. Compare each raw budget separately. At fixed budget a seed repeat is an excellent numerical reproducibility control. Changing from 1M to 2M fails the agreement gate. The train and validation worst absolute CSI NMSEs are .06006 and .06062, and the worst action ΔH NMSEs are 1.79162 and .95960. Validation regret reaches .000261 bit/s/Hz. [High-budget gate](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-identity/high-budget-gate.json)
2. **Independently certified finite support.** Reconstruct the continuous stationary points on the original finite triangles. Verify open-segment visibility, physical endpoints, reflection law, absolute path delay and Jones-polarized material response. Require at least one individually agreeing record at every available budget and seed for stringent common support. The per-record tolerances are 2 mm at the reflection vertices, 2 ps in delay and 3.5% complex coefficient error with a 2e-10 absolute tolerance. The independent field uses one solution per certified ordered identity. That field is separately labeled as incomplete and support-conditioned. It leaves the complete native multiset in place.
3. **Unresolved support or multiplicity.** Keep all raw records and their signed contribution. Geometrically repeated slots can pass the same certificate while physical multiplicity remains unresolved. An unmatched native row, invisible witness or a mode seen at only one budget remains an uncertainty rather than a negative training example. A certificate conditional on an archived interaction word is an auxiliary finite-field target. A geometry-only discovery experiment cannot use those test words as input.

The four partition receipts show 1M four-source versus two-source CSI NMSE between 3.28e-15 and 3.30e-15 and 2M two-source versus one-source between 2.34e-15 and 2.72e-15. Each preserves the measured full path multiset. The 2M direct four-source run hit the 32 GiB protection and remains unavailable. The cross-budget difference is far larger than either observed width perturbation, so the demonstrated evidence points to discovery and recording changes. It leaves a budget-by-width interaction unmeasured. [Raw comparison and partition receipt identities](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo/reference-l40-1m2m-comparison.json)

For each state the attribution reconstructs \(H_{1M}-H_{2M}\) with all raw records. Action rows take that signed difference after subtracting Control separately for each budget. Squared field energies and signed cross terms use the 2M reference denominator.

| Comparison | 1M-only identities | 2M-only identities | Extra slots of shared identities | Matched field shift | Signed cross terms | Total NMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Control CSI | .02704 | .01167 | .02026 | 7.53e-9 | +.00108 | .06005 |
| Validation Control CSI | .02708 | .01164 | .02063 | 8.16e-9 | +.00123 | .06058 |
| Train Positive ΔH | 1.03507 | .48094 | .97856 | .000126 | −.70308 | 1.79162 |
| Validation Combined ΔH | .83066 | .01558 | .57737 | .00000390 | −.46402 | .95960 |

Validation Control has 951 shared identities whose native slot count changes. The independently common finite-support certificate contains 7,185 identities at Control and 7,173–7,188 across validation actions. Control has 12,262 of 13,267 individually agreeing records at 1M and 10,916 of 11,895 at 2M. These raw-record counts include multiple records of one word. The largest validation Control contributor is UE 35, TX 39, object 137_001, primitive 1247. Its physically verified specular length is 35.64162 m and its reflection-law residual is 3.14e-16. The independently calculated polarized coefficient is approximately −2.5655e-4 − 1.8981e-4j. The 1M archive contains it and the 2M archive omits it. Another 2M-only collection contains independently valid modes. The evidence supports coverage changes in both directions, alongside changed multiplicity. Compacted archives cannot identify the exact pre-refinement candidate, hash-collision or buffering mechanism for each omission. The finite certificates and all signed cross terms remain available separately. [Physical audit, per-state certificates and accounting](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/trusted-wave-operator/reference-final/result.json)

## Spatial propagation layer

For every panel, solve the real high-order geometry on two of its four actual TX ports. The port selection is frozen from four training groups. Keep the full-field direct and first-order solver on every TX port. Reuse each distinct order-two/three finite interaction chain on other ports of its physical panel. If two sampled ports observe the same ordered primitive chain for one RX, use the nearest source for that chain. Every other distinct seed chain is retained. On the dense validation packet there are 11,370 high-order identities at unsampled ports, of which 11,160 occur in the transported bank. The bank proposes 12,696 modes and includes 1,536 absent from dense geometry. The operator compresses expensive geometric solves while rendering all candidate identities.

For a chain of frozen interaction vertices, retarget the first leg to the destination antenna port. Recompute the world-space antenna direction, port rotation and polarized antenna field. Construct the TE/TM axes and their inter-bounce basis transforms and execute the calibrated slab response at each angle. If \(L_q\) is the retargeted total path length and \(J_q\) the projected Jones cascade, the network predicts a continuous gain \(g_q\) and an extra local length \(\delta L_q\). The emitted field is

\[
  H_m(f)=\sum_{q\in m}
  \frac{c\,g_q J_q}{4\pi f_c (L_q+\delta L_q)}
  \exp\!\left[-\frac{2\pi i f}{c}(L_q+\delta L_q)\right].
\]

The sparse measured-port field is preserved exactly. A shared **706-parameter** MLP with widths 19, 32 and 2 uses endpoint displacement, direction, orientation, incidence, aperture and Actor context across all 16 panels. Exact analytic frequency synthesis and calibrated slab constants are shared. The data-driven ablation uses the same features, width, optimizer, epochs, seed, activated mode bank and channel loss. It mixes seed-port mode fields with learned complex weights. Two CPU seeds ran 12 epochs per method with equal CSI and paired ΔH loss weighting. The explicit forward implementation is used in differentiable Torch training and in the checked NumPy renderer.

The retargeted chain is a near-port approximation with fixed interaction vertices and an unverified destination visibility leg. Learned gain can attenuate a poor transported candidate. A path missed at all seed ports remains outside the bank. Panel weights are shared across the array and chain transfer in this experiment is local to each panel. Sensor conditioning across separate panels, local Actor-specific updates and larger displacements remain research tasks.

## Full64 validation

| Method | Dense-geometry full CSI NMSE | Dense-geometry ΔH NMSE | Dense-geometry phase P95, rad | Raw 100K CSI NMSE | Raw 100K ΔH NMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense finite solver | 0 | 0 | 0 | .10937 | .41703 |
| Fixed spatial interpolation | .002295 | .01396 | 1.3233 | .10811 | .41954 |
| Modal SVD | .000730 | .00922 | .1700 | .10998 | .42726 |
| Modal ridge | .000698 | .00854 | .1669 | .10988 | .42510 |
| Deterministic retargeted Jones | .000555 | .00322 | .0625 | .11000 | .42259 |
| Equal-budget data-driven NN | .006217 | .09033 | 1.4829 | .11315 | .39091 |
| Neural retargeted Jones, seed 701 | .000260 | .00164 | .0899 | .10931 | .41810 |
| Neural retargeted Jones, seed 703 | .000269 | .00181 | .0918 | .10941 | .41802 |
| Previously archived deterministic fast retrieval | — | — | — | .05090 | .20787 |

On the high-order block alone, the neural Jones model reduces the unlearned transport ΔH NMSE from .01970 to .01180/.01414 across the two seeds. The full-field phase tail is higher than unlearned Jones. Aggregate raw native CSI shows no substantial improvement over the dense finite solver. The deterministic fast retrieval archive has lower raw error on this group. Full raw 100K action regret is zero for the listed methods in this one validation group. At 1M, all methods tested here have .000917 bit/s/Hz regret and preference accuracy .167. At 2M they have zero regret and preference 1. Seed 701 yields raw 1M and 2M CSI/ΔH of .10270/.61728 and .09716/.72737 on the three common action states. [Evaluation by reference](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/trusted-wave-operator/frozen-eval.json) · [Previously archived retrieval benchmark](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo/full64-eval-final.json)

## Real geometry and mechanics cost

| CPU experiment | Dense finite field | Neural spatial operator | Included stage |
| --- | ---: | ---: | --- |
| Six validation states | .781 s | .688 s | warm geometry and rendering |
| One new legal action | 7.095 s | 6.992 s | common history, mechanics, cold discovery and field |
| Eight new legal actions | 3.322 s | 3.248 s | history, parallel exact mechanics, warm discovery and field |
| Two moving Actor poses | 1.259 / 1.182 s | .973 / .910 s | warm field stages after about 4.93 s cold discovery per pose |

The branch totals are sums of measured stages using the same legal states and shared workflow. Scene compilation is separately recorded in the machine receipt. On the eight unseen actions, full dense-field ΔH NMSE is .00195 for neural Jones, .00269 for deterministic Jones and .00481 for SVD. The neural and unlearned Jones branches take effectively the same total time. The measured saving over the dense branch comes primarily from sparse geometric solves. The Actor cases produce 194 and 222 sparse seed rows touching the Actor and the neural field CSI NMSE is .08315 and .09011 against raw. SVD is slightly lower on both. The cost pair changes both Actor and RX state.

The archived original SDK needs a median 33.92 s per 1M state and 60.47 s per 2M state in its own Full64 acquisition, with different discovery and reference quality. The archived L40 frequency result is .240 ms for exact vectorized CIR-to-CFR. These stage times do not establish a matched-accuracy end-to-end speedup of the spatial model. [Live CPU timings](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/trusted-wave-operator/live-eval.json) · [Archived L40 spectrum](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-identity/spectral/l40-gpu1.json)

## Next data and model gate

Retain the 504 release and its schedule. First add a small development-only controlled suite for near-surface transitions and Actor occlusion with independent finite certificates, matched single-array and joint-panel motions, and archived raw slots and separate uncertainty fields. Hold out whole Actor routes, UE regions and mechanical pose sectors. Mask partial specular losses to certified support and compare predicted full fields against fixed engineering and alternative raw references separately. Measure spatial transfer at shared array sampling budgets with the deterministic baseline and report withheld group and action phase tails. Expand a balanced dataset only after the model improves the no-learning spatial block at equal physics and runtime, passes distinct held-out route cases and preserves decisions across verified raw references. This experiment demonstrates a bounded geometric-field accuracy gain at essentially the same sparse runtime. Generalized native-quality acceleration and active Actor mode discovery remain open.

The targeted CPU regression passed 24 tests. NumPy and Torch CPU output differences were below 1.9e-11 absolute for both new methods. The GPU replay entry point accepts existing weights, a memory cap and a CPU parity package. This study did not dispatch that optional replay. [Study provenance](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/trusted-wave-operator/receipt.json)
