# PNWO-V2 adaptive finite-surface experiment

## Reference status

The 504-state development corpus and the 63 archived native solves stay frozen. This turn did not run native CUDA. At fixed ray budgets the archived seed/repeat differences are close to numerical precision. The 200K versus 500K Full64 validation comparison still gives .06976 CSI NMSE and .5325/.8766 paired ΔH NMSE for Positive/Combined. The native MRT winner changes. In the oriented 200K→500K Control decomposition, the relative energy of new identities is .01236, lost identities .01699 and unmatched same-key slots .03939. Cross terms matter. These figures concern record ensembles, with no claim that all same-key slots are redundant physical trajectories. [Previous receipt and reference analysis](pnwo-prototype.md)

The new 24-state procedure compares the same two Full64 groups, three paired poses and seeds 42/43 at 1M/2M, reusing the archived 500K files. It compares complex absolute and paired responses, physical-support multisets and native rewards. A completed solve has an independently verified CIR and path/channel digests. The solver preserves the archived max-path cap and mechanisms. Check realized per-source path counts and discovery changes before interpreting stable repeated seeds as stable physics. Each in-flight attempt gets a fresh staging directory. A rerun checks existing receipts and solves only missing states. The 63-solve archive is read-only. [Reference entry point](../../scripts/research/pnwo_reference.py)

For reference qualification, compare 500K↔1M↔2M on the same physical endpoints. Keep separate improved and unresolved cohorts. A provisional target for strong actions is <.01 absolute NMSE, <.1 ΔH NMSE and native regret at most \(10^{-4}\) bit/s/Hz. For persistent same-key disagreements, validate finite surfaces, law of reflection, material, segment visibility and hit locations with an independent geometric solve. Preserve the original complex CIR when analyzing any duplicated records and report the effect of coherent consolidation as a separate diagnostic. A numerical repeat, a higher ray count or an average over disagreeing budgets does not independently supply a physical reference.

## Representation and solver

PNWO-V1 placed area-capped receivers and emitters at triangle centroids. Its covers were shaped by training endpoints and coarse spatial diversity. V2 uses finite triangle apertures and treats the local incident/output directions as continuous angular coordinates. It uses the same static mesh assets, moving vehicle mesh and native-calibrated material laws.

The static global atlas uses spatial bounding-box screening, the largest triangle areas and local KD-tree neighborhoods. The Full64 atlas screened 36,625 leaves of 3,238,070 static triangles against 144 training-position-only design links. It found 44 static leaves with visible finite one-bounce hits in those design links. The atlas preserves a ranked, nested leaf hierarchy and has area and uniform controls. The local activation variant also screens receiver locations against a fixed unactuated BS envelope. Vehicle apertures come from the posed actor's local triangles. V2 ranks finite reflected hits and then large unfilled apertures. Static mesh and BVH are reusable. An unchanged RX/Actor pose shares the local atlas. Repairs for moving vehicles use the actor-local BVH and update the actor vertex and incidence data; the current implementation still rebuilds the activation for a changed environment rather than incrementally reusing intermediate interaction tables.

For a selected geometry tuple \((P_1,\ldots,P_\ell)\), propagate the source image through each plane. The continuous hit coordinates come from reverse plane intersections. A hit must lie on its finite triangle, reflect to the incident side and pass open-segment visibility. The multi-order search has a geometric envelope and a bounded number of active early leaves. It can miss physically valid routes. The ray-tube field is
\[
H_q(f)=\frac{\lambda_c\,e^{-j2\pi fL_q/c}}{4\pi L_q}\;
  e_R^\mathsf T U_{\mathrm{out},\ell}
  \bigl[J_\ell B_{\ell,\ell-1}\cdots J_2 B_{2,1}J_1\bigr]
  U_{\mathrm{in},1}^\mathsf T e_T,\qquad
  B_{i,i-1}=U_{\mathrm{in},i}^{\mathsf T}U_{\mathrm{out},i-1}.
\]
The bracket is \(J_1\) for one interaction. Here \(U\) has the actual TE/TM Cartesian column vectors, \(J\) contains slab reflection at the exact incidence angle, and \(L_q\) is total unfolded length. This angular-mode implementation uses stationary geometric optics and a single spreading term. It does not integrate edge diffraction or model near-field surface coupling. The finite boundary is a hard geometric gate. [Sionna specular search and ray-tube convention](https://nvlabs.github.io/sionna/rt/tech-report/S3.html)

The shared local scattering kernel operates on incident angular and polarization modes, and the transmit injection selects the modes at the actual endpoints. This is \(H=H_{\rm LOS}+R K_\theta T\) as an angle-dependent operator. Its finite routes and per-mode coefficients are evaluated for the query; it is not a fixed dense matrix reusable unchanged under a visibility transition. The static atlas and geometry activation depend on the environment and unactuated BS anchor. The union of exact TX position/orientation pairs merely deduplicates work. A signed readout of the shared unique TX modes directly computes the delta without using Control CSI. On the Full64 validation group, its maximum error against a difference of rendered channels was \(1.25\times10^{-20}\). NumPy and PyTorch coarse CPU fields agreed within \(4.83\times10^{-16}\).

The 1/2/3-plane calibrations independently use coordinate-sign unfolding for total length, enforce the reflection law, and compare complex polarimetric fields with the existing physical implementation. Maximum field difference \(1.68\times10^{-19}\). A 0.5 mm TX displacement changes the solved hits by up to 0.404 mm. A displaced finite aperture is rejected. These controlled checks validate dimensions and numerical physics, while Town02 tests assess support quality.

## Audit and observed support deficit

Native hit positions from train/validation path tables are used for diagnostics only. Coordinates, areas and materials of the original surface samples are in the coverage artifact. Finite support means that every interaction projects into an actual selected triangle with plane residual below 0.5 mm. This produces an upper bound on representable routes. The stricter V1 centroid diagnostic also demands distance under one quarter wavelength. Missing native terms are synthesized coherently. There is no sum of per-path powers or use of test-fold labels.

| Native records in audited Full64 development poses | V1 finite upper bound | V1 centroid radius | V2 1,024 finite upper bound |
|---|---:|---:|---:|
| LOS, 82,240 | 100% | 100% | 100% |
| Static first order, 232,053 | 1.78% | .059% | 13.21% |
| Static second order, 150,020 | 0% | 0% | 0% |
| Static third order, 24,512 | 0% | 0% | 0% |
| Actor–static, 56 | 0% | 0% | 39.29% |

LOS percentages mean the aperture-based condition is vacuous for zero interactions. Actual direct visibility is checked separately. The inspected Full64 development archive had no Actor-only label; the two separate native cost poses had 29 and 85 Actor-involved records in total. V1 covered none of those records. V2 recovered 22 of 56 mixed records at the finite-aperture level, with no actual accepted Actor chain in the measured Full64 experiments. The bounded ordering screen remains a second bottleneck. The Reduced local variant produced 24 valid Actor contributions across its ten validation groups and its maximum integrated Actor field energy fraction was .01189. It also exercised three-hop transport in the training split. The native Full64 validation Control had coherent missing-field energy .1881 under the original centroid test and .1307 under the 1,024-leaf finite-support test. On that Control, V2's independent LOS field scored \(2.05\times10^{-8}\) in class NMSE, whereas static first and second order scored 1.140 and 1.0002. The lower upper-bound omission energy does not imply that the actual recovered field is calibrated as an ensemble.

## Spatial, angular and learning experiments

All results are fixed 100K observations. Full64 has one independent validation group; Reduced has ten. The original independent paper test is outside the experiments. The labels and the higher-resolution geometric teacher are kept separate.

| Full64 validation method | CSI NMSE median | ΔH NMSE median | Phase P95, rad |
|---|---:|---:|---:|
| Previous deterministic retrieval | .05090 | .20787 | 2.6500 |
| Previous 1M Proposal | .05942 | .27676 | 2.6523 |
| Previous 1M Direct | .18870 | 15.98870 | 2.8790 |
| V2 global adaptive 16 | .24450 | .60561 | 2.8545 |
| V2 global adaptive 64 / 256 / 1,024 | .21873 | .59948 | 2.8072 |
| V2 local 256 / 1,024 | .21770 | .62577 | 2.7008 |
| Area or uniform 64 | .18808 | .58467 | 2.8563 |
| V2 16, fine-teacher distillation | .24673 | .60662 | 2.8545 |
| V2 16, separate fit to frozen native labels | .19076 | .58568 | 2.8584 |

Area/uniform 64 produced only the direct field on this validation group. Its nominal leaf budget is therefore not evidence of reflected-path coverage. From global 16 to 1,024, first-order predicted coherent energy relative to total native H rises from .0581 to .1418. Second order remains \(2.14\times10^{-6}\) and third order zero. On local 256, first-order energy reaches .2957, while higher-order coverage still falls short. The global geometry time was .46/.97/1.33/2.49 s for 16/64/256/1024 on six states; build 33.51 s and cumulative process RSS 1.41–1.53 GiB before the control strategies. The local 256 evaluation reused the rank computation from the preceding level and used 1.43 s geometry plus .056 s wave compute. Visibility, not nominal leaf count, defines the valid interaction modes.

On the same coarse geometry, quantizing only the material incidence angle to intervals of 22.5° yields .32679 absolute and .64164 differential NMSE. At 5.625° they are .24169/.60350, and at 1.40625° .24490/.60554. These differences are against a finite reference and need not improve monotonically. Phase, antenna orientation, reflection hit points and polarization frames stay continuous throughout this ablation. Reduced local activation improves absolute CSI over the previous LOS-dominated result from .42594 to .32948. Its median ΔH NMSE remains 1.0. On Reduced, the coarse and fine validation fields give the same median scores. Distilled and native-fitted medians are .32949 and .33207 CSI NMSE, with ΔH NMSE approximately 1.0 for both. The additional paths improve absolute coverage on some links; dependable action sensitivity remains open.

The learned operator uses a 2,448-parameter MLP producing a bounded complex \(2\times2\) correction to the local Jones block. It is applied to the incoming wave before the next physical hop. Each of two runs uses the same 16 leaves and train/validation folds for 16 epochs. One fits the 1,024-leaf deterministic teacher, the other fits native CSI, both with absolute plus paired objectives. Evaluation uses no Control CSI. Against the deterministic fine teacher, coarse physical .072376/.111467 becomes .072306/.111344 after distillation. The median prepared tensor execution cost increases from 2.46 to 5.24 ms. This does not establish a useful accuracy/cost win. The native-supervised fit brings the coarse result close to the direct-only comparator. It does not recover the omitted strong modes.

Gradient and energy instrumentation records each epoch's sampled group's incoming, learned and reflected energy by hop, parameter gradients, local scatter gradients and Actor gradients. In the Full64 distillation group's final measurement, one-hop nodes are 87.5% active, incoming energy 520.2 and learned energy .0504 under the recorded pre-spreading convention. The first hidden layer gradient norm is \(2.84\times10^{-4}\). Active static nodes have finite learning signal, and the sampled Actor gradients are zero because no accepted path illuminates those nodes. Evidence points to angular/spatial support for static high orders and absent accepted Actor interactions, before width of the scatter network.

## Mechanics and next corpus

A four-process implementation restores one exact shared Control snapshot in each worker and invokes the original tick/collision logic. It retained both single- and dual-panel actions and validated full mechanical state identity against the first 16 serial branches. Warm 1/8/32/128-action time including V2 geometry and wave evaluation was .89/1.48/4.03/15.07 s. The 128-action batch used 12.36 s mechanics, 1.23 s geometry and 1.41 s NumPy wave computation, or 8.50 actions/s. The shared prefix was 1.64 s and offline atlas 33.84 s. This is a throughput check with explicit constraints, not an equal-quality comparison with native RT or a GPU benchmark.

Keep the 2,000-state draft at 250 independent groups with eight states each, 160 Full64 groups and 90 Reduced. Use new route/spatial folds before evaluating a method on them. The controlling budget remains the measured 500K provisional estimate of about 6.32 L40 hours and 3.0 GiB of compressed channel/path capture before storage duplication and any 1M/2M escalations. The production generator still has the previous frozen six-action/100K contract. Extending and freezing the new production split, selecting a reference profile from the higher-budget run, and measuring its actual one-state cost are prerequisites for a legitimate new production launch. [Provisional cohort and budget](pnwo-prototype.md)

The next representation experiment should screen second- and third-order modes by conservative finite-plane/envelope bounds, using continuous coplanar aperture unions and a physically controlled selection of Actor/building interactions. Validate the residual field on the original code's exact material/polarization/visibility checks and matched high-budget cases. Device-parity and L40 end-to-end throughput remain pending. None of the CPU timings imply equal-accuracy acceleration, a ready world-model teacher or an independent neural contribution.

## CPU reproduction

Run from the repository root. Choose unused output names. Sixteen existing native, wave and mechanics tests passed. A CPU smoke check revalidated completed native data from the atomic resume path without initializing CUDA. The Torch script uses the configured independent environment.

~~~bash
S=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-v2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-full/bin/python scripts/research/pnwo_v2_study.py \
  --out "$S/full64-cpu-replay" --scale full64 --sizes 16 64 256 1024 \
  --train-groups 8 --resolution-baselines
/root/anaconda3/envs/pointnet_gpu/bin/python scripts/research/pnwo_v2_train.py \
  --study "$S/full64-cpu-replay" --out "$S/full64-cpu-train-replay" --threads 4 --epochs 16
.venv-full/bin/python scripts/research/pnwo_v2_eval.py \
  --physical "$S/full64-cpu-replay" --trained "$S/full64-cpu-train-replay" \
  --out "$S/full64-cpu-eval-replay.json"
~~~
