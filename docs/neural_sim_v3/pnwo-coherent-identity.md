# Coherent propagation identity and physical operator compression

The experiments use the frozen Full64 development groups and the existing native convergence archive. The two Full64 cost poses supply a separate diagnostic with vehicle interactions. The official test fold, original CIR records and native training labels are untouched. CUDA timings for the new modules and 1M/2M native agreement remain pending at the time of this report.

## Finite propagation identity

An identity starts with the physical TX port, RX port, and ordered interaction type, object and primitive. Each archived record retains its own vertices, time delay and complex port coefficient. The independent certificate unfolds the prescribed planes, checks the physical triangle containing each continuous reflection point, checks every open leg with the compiled static and posed-Actor BVH, and recomputes the reflection direction, TE/TM basis, slab coefficients, distance and carrier phase. The comparison uses the native baseband frequency grid and reconstructs native CSI from **all** original CIR coefficients before attribution.

| Full64 validation Control, 100K | Native records | Ordered identities | Repeated identities | Repeated identities with one independently verified finite solution |
| --- | ---: | ---: | ---: | ---: |
| LOS | 2,432 | 2,432 | 0 | 0 |
| Static first order | 6,853 | 5,571 | 1,088 | 1,087 |
| Static second order | 4,454 | 4,308 | 146 | 146 |
| Static third order | 730 | 730 | 0 | 0 |

- **A, independent trajectories.** The 2 mm audit found 6,955 pairs with separated finite trajectories within common object and interaction sequences. Those contributions are kept distinct.
- **B, tessellation aliases.** Equal object or planar coefficients are insufficient for merging. The audited validation case supplied no positive match for near-coincident *different* primitive identities under this tolerance. Mesh seams remain a separate identity problem.
- **C, channel decomposition.** The archived run projects to the configured V/V port. TE/TM responses are calculated coherently through the Jones cascade. The repeated buckets lack evidence of distinct polarization or diffuse channels. Diffuse reflection was disabled in this solve.
- **D, numerical multiplicity.** The leading example uses UE 35, RX 0, TX 39 and object `137_001`, triangle 1247. Both native hits lie within 0.129 mm of the one finite visible point. The independent reflection-law direction error is \(3.14\times10^{-16}\), the native delays differ from the finite solution by 23 and 37 fs, both amplitudes agree within \(1.8\times10^{-6}\) relative error, and phase errors are 0.000388 and 0.000634 rad. The slab inputs are \(\epsilon_r=3.91\), \(\sigma=0.0280622\) S/m, thickness 0.1 m, and scattering coefficient zero. Across first order, 79 extra rows were byte-identical in the archived hit, delay and coefficient fields. This is evidence for numerical duplication in these cases.
- **E, matching ambiguity.** The deployed geometry comparison requires the ordered finite points, surface normal, material and propagation direction to agree. Ambiguous assignments are excluded from the matched term and retained in the residual. The stricter tests rejected zero old spatial matches for static orders one through three on the 100K Control. Additional geometry modes with a finite certificate are recorded separately from failed witnesses.

The installed Sionna discovery pipeline combines shooting and bouncing rays, candidate deduplication and subsequent image-method refinement. Distinct discovery candidates could converge to the same finite solution. The archived files record the compacted field and omit pre-refinement hashes, so this remains an explanation to test by instrumenting a bounded replay. The maximum exported rows per TX port rose from 290 to 306 to 315 across 100K, 200K and 500K. The configured path cap was 1,000,000 per source. Those compacted counts cannot establish whether an earlier candidate buffer saturated. [Sionna RT path solver](https://nvlabs.github.io/sionna/rt/api/paths_solvers.html) · [Sionna RT technical report](https://nvlabs.github.io/sionna/rt/tech-report/S3.html)

## Complex error and reference stability

Each mismatch below is a signed complex field. Its reported contribution is \(\lVert e_i\rVert^2/\lVert y\rVert^2\), and each pair contributes \(2\operatorname{Re}\langle e_i,e_j\rangle/\lVert y\rVert^2\). For paired actions the subtraction is applied to every component before computing either term.

| Full64 frozen 100K field | Control CSI | Positive ΔH | Combined ΔH |
| --- | ---: | ---: | ---: |
| Native field omitted by deployed finite discovery | .00976 | .24043 | .05874 |
| Native modes failing the independent finite or visibility check | .000342 | .003904 | .000694 |
| Additional certified finite modes | .04622 | .09410 | .07759 |
| Matched amplitude difference | 1.19e-10 | 3.22e-10 | 2.99e-10 |
| Matched phase difference | 3.35e-8 | .0000162 | .0000107 |
| Additional coherent native records in matched identities | .04920 | .02632 | .17997 |
| Signed cross terms | +.00385 | −.01760 | +.00357 |
| Total | **.10937** | **.34717** | **.32057** |

The two action values use the three-state overlap with the high-budget profiles. The wider six-state validation result remains .10937/.41703 for all orders and .10465/.33829 for LOS plus one order. The independent certificate diagnoses the gap and leaves the deployed field unchanged. Conditioning a calculation on archived native support gives a single-record and multi-record-first static residual of order \(10^{-8}\) and \(10^{-9}\), respectively. These figures measure physics on known support and do not establish deployable CSI accuracy.

The 100K same-seed repeat and seed-43 comparison preserved the identity multiplicities in this group. With seed 42, the budget increase to 200K changed multiplicity in 1,314 of 10,864 shared Control identities. The increase to 500K changed it in 1,434 of 10,127. Relative to the 100K action field, the 500K Positive and Combined ΔH disagreement is .824/.890, while the energy of the shared-identity slot-change term is .581/.750. New and lost support and signed interference contribute the rest. These quantities describe disagreement between native references and cannot be subtracted as a scalar noise correction from model error.

The archived 63 solves provide a different comparison with the 500K field in the denominator. For the Full64 validation group, 200K-to-500K Control CSI NMSE was .06976 and Positive/Combined ΔH NMSE was .53250/.87660. Native MRT regret was .001110 bit/s/Hz. Within each tested budget, comparing seeds 42 and 43 gave absolute CSI NMSE at roughly \(10^{-15}\) and this validation group's action ΔH NMSE below \(6\times10^{-10}\). The remaining reference discrepancy is associated primarily with the tested budget change. [Archived convergence audit](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo/reference-audit-v2.json)

The independently generated geometric modes were locally stable across the five validated actions. The four single-axis variants retained all 4,733/3,677/118 first-, second- and third-order physical link/primitive chains. The Combined action retained 4,733/3,676/118, with one unresolved or removed second-order chain. Its P95 motion of the persistent reflection points was 0.061/0.124/0.213 mm by order. A one-to-one same-plane check within 5 mm found no seam candidates here. Wider motion and seam transitions remain unverified.

On the two moving Full64 cost poses, all 29 and 85 archived Actor-interaction identities independently resolved to finite visible trajectories. With the native support supplied, the recomputed Actor field alone matched its raw native sum at 1.12e-6 and 1.90e-6 NMSE. Most of the raw coherent field energy came from mixed building–vehicle interactions. Geometry-only search discovered a different Actor set. Its signed Actor residual energy divided by total native CSI energy was .00333 and .00588. Native Actor-field energy was .000630 and .000404, while the emitted Actor energy was .00332 and .00584. The corresponding cross terms between the emitted Actor field and the negative native Actor field were −.000620 and −.000364. These cost poses have different Actor and RX locations at 0.9 and 1.2 seconds and are not a controlled MA action pair.

## Stronger spectral baselines

At a fixed carrier, the current operator already has the complex carrier coefficient \(a_q(f_c)\) and delay \(\tau_q\) for each mode. The test keeps the coefficient fixed over the nominal band and computes \(a_q(f_c)\exp(-j2\pi\nu_m\tau_q)\). For uniformly spaced subcarriers, the step factor \(\exp(-j2\pi\Delta f\tau_q)\) is reusable. The gridded FFT evaluated here is an oversampled Taylor-corrected approximation of type-1 synthesis. An exact length-grid FFT would require on-grid delays. The experiment uses its own implementation. [FINUFFT mathematical definitions](https://finufft.readthedocs.io/en/latest/math.html)

| Nominal six-state CPU block | CSI NMSE | ΔH NMSE | Phase P95 (rad) | ms |
| --- | ---: | ---: | ---: | ---: |
| Dense 64-tone analytic | 0 | 0 | 3.4e-17 | 46.25 |
| Vectorized CIR to CFR | 0 | 0 | 3.4e-17 | 49.54 |
| Exact delay recurrence | 3.0e-31 | 7.35e-29 | 2.02e-15 | 17.88 |
| Gridded FFT256, Taylor degree four | 1.10e-9 | 5.55e-8 | .000522 | 98.35 |
| Fixed interpolation, 4 tones | .00170 | .07529 | 1.318 | 8.14 |
| Fixed delay basis, 4 tones | .01586 | .01408 | .1395 | 8.15 |
| Training SVD, 4 tones | 5.92e-6 | 3.56e-5 | .00868 | 8.18 |
| Learned ridge, 4 tones | 5.69e-6 | 3.49e-5 | .00850 | 8.15 |

| Anchor count | Fixed interpolation ΔH NMSE | Fixed-delay basis | Training SVD | Learned ridge |
| ---: | ---: | ---: | ---: | ---: |
| 2 | .15037 | 8.249 | .03523 | .01446 |
| 4 | .07529 | .01408 | 3.56e-5 | 3.49e-5 |
| 8 | 2.61e-5 | 6.31e-10 | 3.33e-11 | 1.46e-8 |
| 16 | 5.49e-17 | 2.69e-29 | 3.60e-12 | 1.01e-17 |

The four-tone ridge fit costs 0.271 s and the SVD fit for all ranks costs 0.355 s. In the second/third-order block at four tones, SVD is stronger than ridge (.000503 vs .000853 ΔH NMSE). With the all-order four-tone learned weights frozen, a 4× band or a 4× excess-delay scale raises ΔH NMSE to .220, and a 16× band raises it to .230. Changing the modeled center to 2.4 or 3.6 GHz, holding the stored constitutive parameters fixed and recomputing the slab and carrier, gave 9.53e-6 and 2.36e-5. These are operator stress tests. They supply no frequency-generalization claim with native reference or measured material dispersion.

Exact recurrence is the current full-fidelity choice for this coefficient model. The learned map saves some local work at nominal bandwidth when small error is allowed. Its gain against SVD is small and reverses on one block. GPU resident synthesis, phase, timing and peak memory logging are available through `pnwo_spectral_device.py`. The PyTorch CPU replay reproduced the analytic reference. The new L40 result is pending.

## Compressing the high-order block

The prototype preserves the full deterministic LOS and first-order block and only solves the second/third-order geometry on selected real TX ports. For the four ports on one panel, the known straight endpoint distance removes a phase trend even when the direct path is occluded. A complex modal projection then decodes the remaining ports and restores their known phase. Both SVD and ridge use the same pivoted-QR physical port subset and preserve the exact values on sampled ports. Four frozen training groups fit the covariance, including signed action differences. The dense 8,192-direction geometry in the validation group supplies the evaluation reference. Training never reads an evaluation native path or CSI.

The median panel rank capturing 99% training energy was three. At two ports per panel the held-group **high-order** ΔH error was .10685 versus .11537 for SVD, and the **all-order** error relative to dense geometry was .00854 versus .00922. At three ports these errors were .04047/.00323 for learned and .05423/.00433 for SVD. At four ports the recovered field agreed with the full block.

On a separate actual sparse-geometry experiment using 2,048 directions, reducing from 64 to 32 solved ports cut high-order geometry from 423 ms to 274 ms and total block time from 441 ms to 389 ms. High-order ΔH NMSE was .0810. At 48 ports the total increased from 443 ms to 479 ms, with .0301 ΔH NMSE. This tests a learned approximation of physical computation preceding frequency synthesis. Matching raw native fidelity, robustness to moving vehicles and an end-to-end equal-quality speedup remain open.

## Complete action cost

The CPU timing used four exact mechanical workers and the whole-mesh BVH. It evaluated unseen small legal actions with independent mechanical branches. Mesh construction was 36.18 s and the reusable common mechanical prefix was 1.63 s. Cold frozen geometry preparation was 4.60 s. A 0.25 s shift of the Actor pose alone invalidated the discovery cache and cost 4.45 s to prepare again. The previous high-budget six-state warm 2.12 s result uses another search budget and excludes mechanics.

| New legal actions, 2,048 directions | Cache | Mechanical s | Geometry s | Wave s | Complete s | Actions/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Cold | .406 | 4.529 | .018 | 4.962 | .20 |
| 8 | Warm | .745 | .871 | .042 | 1.678 | 4.77 |
| 32 | Warm | 3.017 | 1.755 | .087 | 4.904 | 6.53 |
| 128 | Warm | 12.340 | 5.343 | .338 | 18.144 | 7.05 |

The archived V1 L40 timing used its own geometry and execution configuration, with 1/8/32/128 actions in 1.916/4.192/12.354/46.950 s. The numerical receipt still covers only that older module. None of these times is a matched-accuracy speedup over raw native RT.

## Next reference release

Keep the frozen 504 states as a 100K engineering protocol. Preserve all raw records. Store the independently certified identity and ambiguity report in a second table. Freeze time, physical configuration, seed, ray budget, path cap, interaction flags, emitter chunks and the installed SDK revision alongside each state. Adopt a higher raw budget only after the two-seed 1M/2M comparisons on both paired groups meet the declared engineering criteria (CSI NMSE < .01, resolvable ΔH NMSE < .10, native decision regret ≤ .0001 bit/s/Hz). This certifies agreement for those probes. It leaves wider coverage and physical correctness subject to the certificate and further grouped validation. If the gate fails, instrument discovery before authorizing a larger release and store the unresolved identities separately. The conditional 2,000-state plan uses 250 groups of eight, including 160 Full64 and 90 Reduced groups, with newly held out environments.

Machine-readable outputs and exact input hashes are listed in the [study receipt](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-identity/receipt.json). The [earlier high-order report](pnwo-high-order.md) contains the original coverage and V1 CUDA receipt. The targeted CPU regression passed 19 tests.
