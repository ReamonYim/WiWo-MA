# Physics-executed neural wave operator prototype

## Native reference qualification

The audit verified the channel and full path SHA-256 records and rebuilt CFR from CIR for all 63 archived L40 solves. The largest archived CIR-to-CFR reconstruction NMSE was $3.33\times10^{-14}$. Each run used the frozen actuated TX, RX and Actor geometry at its archived physical time. Budget and seed are the varied solver inputs. Repeated solves at the same seed have a maximum complex CSI NMSE of $7.32\times10^{-15}$. The paired same-seed ΔH NMSE was at most $5.63\times10^{-9}$. This is numerical agreement at archive precision. Switching 42/43 at a fixed budget gave a maximum CSI NMSE of $1.12\times10^{-14}$ and a maximum paired ΔH NMSE of $1.02\times10^{-8}$ across the sampled groups. Equal-budget seed changes preserved path multisets and the selected action in the inspected comparisons. The solver's specular search combines ray sampling, hashing and an image-method reconstruction. The sampled path count and the physical action are distinct factors. [Sionna RT Path Solver](https://nvlabs.github.io/sionna/rt/tech-report/S3.html)

| Frozen group | 100K → 200K CSI NMSE | 100K → 500K CSI NMSE | 200K vs 500K CSI NMSE | 100K vs 500K ΔH, positive / combined | 200K vs 500K ΔH, positive / combined |
|---|---:|---:|---:|---:|---:|
| Reduced validation | .01107 | .01151 | .02174 | .5764 / .4384 | .5769 / .4323 |
| Full64 train | .07760 | .09567 | .06956 | 1.0951 / .7949 | .9817 / 3.2875 |
| Full64 validation | .07887 | .09668 | .06976 | .6043 / .6407 | .5325 / .8766 |

CSI columns use the median of Control, Positive and Combined. The first two columns normalize by the 100K reference. The third and both ΔH columns normalize by the 500K reference. The earlier .328128 Reduced result was a different archived pose and remains a valid discovery-sensitivity result. At all three budgets the new Reduced group selected Control. In both Full64 groups the 100K/200K/500K winners were Combined/Control/Combined. Scoring the 200K choice with 500K labels incurred .000434 and .001110 bit/s/Hz on train and validation. MRT and the archived $10^{-4}$ bit/s/Hz near-tie tolerance are used throughout. Agreement of the 100K and 500K winners for these groups coexists with substantial complex differential errors.

For the same Full64 validation Control pose, the 200K→500K strict support Jaccard was .693 (one per key) or .651 (with multiplicity). The following is a coherent decomposition normalized by 200K channel energy. Each component is synthesized before its energy is taken. The signed cross term captures interference between components and small reconstruction roundoff.

| Changed native records | Reduced validation count / energy | Full64 validation count / energy |
|---|---:|---:|
| Matched field shifts | 256 / $1.74\times10^{-8}$ | 12,006 / $1.14\times10^{-8}$ |
| New identity | 13 / .006351 | 2,203 / .012357 |
| Lost identity | 4 / .0000318 | 2,765 / .016987 |
| Unmatched same-key slots | 32 / .020620 | 1,829 / .039394 |
| Signed cross term | −.001232 | −.001511 |
| Total | .025772 | .067228 |

The key includes the physical link, ordered interactions and primitive identities. The slot matcher uses minimum-vertex assignment with a 1 mm gate. Same-key residual includes changes in multiplicity and ambiguous nearby geometric slots. Its field energy cannot identify how many are numerical duplicates. It is unsafe to collapse all slots that share a primitive key. For the Full64 validation Positive action, propagation discovery at 200K→500K contributes .193 from new identities, .124 from removed identities and .630 from unmatched same-key slots, relative to the 200K action field energy. The signed cross term is −.095 and total ΔH NMSE in this direction is .853. For Combined, the terms are .522, .077 and .865 with a −.602 cross term, giving total .863. These values illustrate why path counts or isolated powers cannot explain paired channel error. The independent native-support cost-pose regression reproduced the archived per-pose statistics exactly. Earlier native-support reconstruction over Full64 training gave $7.87\times10^{-6}$ CSI NMSE and .00369 action NMSE. Retaining one contribution per geometric identity gave .0494 and .0805. This is a conditional geometry-and-field validation with native supports supplied. [Native-support and oracle results](physical-diagnostics.md)

**Reference protocol.** Keep the 100K corpus for fixed-protocol regression, architecture development and comparisons against existing models. Report its metrics against the named budget. Begin a small 500K/1M/2M paired pilot on the two unstable Full64 groups. Use provisional 500K for new collection only in strata where the higher-budget check supports the intended absolute, differential and decision tolerances. For actions near a solver-discovery floor, report the cross-budget interval and reward gap and label their order unresolved. For this pilot, provisionally require cross-budget CSI NMSE below .01, paired ΔH NMSE below .1 for resolvable actions, and cross-budget decision regret at most $10^{-4}$ bit/s/Hz. Recalibrate those gates against the target deployment error and the physical effect size before dataset-wide use. Keep full path traces for adjudication, including separate coherent support and multiplicity reports. Confidence and fallback rates require a newly frozen cohort.

The measured L40 Full64 per-solve medians were 11.98, 13.79 and 17.16 s at 100K, 200K and 500K. The 63-solve campaign took 677.83 s wall including startup and data capture. In the Full64 validation group, the original 100K targets scored .0990 absolute CSI NMSE and .604/.641 differential NMSE against 500K. The PNWO prediction trained on 100K scored .1969–.1970 CSI NMSE and .638/.899 differential NMSE on the matching three 500K states. Thus budget sensitivity is of the same order as several surrogate errors, and the prototype also loses field fidelity on these states. Normed errors with different denominators or correlated terms cannot be subtracted to assign a fraction of surrogate error to the label.

## Executed operator

The exact mechanical engine supplies each TX element's world coordinates and ZYX rotation. Static samples are finite triangle apertures from the loaded Town02 mesh. Spatial sampling uses only positions from the training Control groups. Vehicle apertures come from its real local triangle meshes and carry the nominal material and rigid transform $p_i(t)=Q_A(t)p_i^A+b_A(t)$. Reuse the static BVH, static visibility graph and the compiled Actor-local BVH. Intersect the current actor against cached static edges and update only the relevant Actor edge rows and endpoint masks. No native path table supplies any of these graph edges, and the control's true CSI is unnecessary at inference. The wave graph can sum an interaction sequence absent from previously observed rays when its surfaces are represented and visible.

At patch $i$, the state $E_i(f)\in\mathbb C^{2M}$ has two projected transverse polarization components for each of $M\in\{1,2,3\}$ local angular modes. For an outward unit direction $d$ and tangent frame $(u_i,v_i,n_i)$, use $(1,\sqrt3 u_i\cdot d,\sqrt3 v_i\cdot d)$ truncated at $M$. Multiply by $\sqrt{[n_i\cdot d]_+}$ and project each tangent with $I-dd^\mathsf{T}$. This produces a real $2M\times3$ projection $U_i(d)$, with signed angular channels and back-face suppression.

For separation $r_{ij}$, $d_{ij}=(p_i-p_j)/r_{ij}$, and current visibility mask $V_{ij}$,

$$
G_{ij}(f)=V_{ij}\frac{\exp(-\mathrm i k_f r_{ij})}{4\pi r_{ij}}
             U_i(-d_{ij})U_j(d_{ij})^\mathsf{T},\qquad k_f=2\pi f/c .
$$

Edges inside four carrier wavelengths are excluded between patches. At the transmitter $T_a$ uses the actual distance, complex spherical phase, local angular projection and the rotated TR 38.901 antenna pattern. At the receiver $R$ projects onto the rotated receiver pattern and multiplies the carrier-wavelength voltage factor once. LOS uses the direct visibility, exact element and receiver locations, the same antenna field convention and phase. Use $f=f_c+f_\text{offset}$ in each segment, with no second carrier-phase factor or delay alignment. The physical corpus operates at 2.8 GHz, 64 tones, single V transmit/receive ports; internal channel polarization has dimension two.

The quadrature uses the patch centroid and weight $A_i=\min(A_{\text{triangle}},0.04\,\mathrm{m}^2)$. The local matrix is

$$
S_{\theta,i}(f) = \mathrm i k_f A_i
  \left[\operatorname{diag}(r_{\rm TM},r_{\rm TE},\ldots)+\Delta_\theta$i$\right].
$$

The TE/TM terms are lossy finite-slab amplitudes evaluated at the carrier and a representative 45-degree incidence. The basis uses local tangents. A shared 11→48→48→$2(2M)^2$ MLP supplies real and imaginary bounded entries. Its input is material, surface frame normal, scene-relative patch position and Actor membership. Symmetrization is in this local convention. It imposes neither a measured reciprocity condition nor global passivity for the truncated discretization. Start from zero learned correction and compute each of the first three interactions in the differentiable forward pass,

$$
E^{(1)}=S_\theta T_a,\qquad
E^{(l+1)}=S_\theta G E^{(l)},\qquad
\widehat H_a=H_{\rm LOS,a}+R\sum_{l=1}^{3}E^{(l)}.
$$

The $\mathrm i k A$ quadrature and angular and polarization projections accompany the radiative kernels. This finite-aperture approximation does not reproduce an exact polarimetric plane-mirror chain or reactive near field. All geometry is Float64, all summed fields complex128. In differently moving environment states the Actor frame and visibility change. At equal RX/Actor state, $R,G,S_\theta$ are common and $\widehat{\Delta H}$ can be computed by replacing $T_a$ with $T_a-T_c$ and the direct term with its difference. In this factorization $K_\theta=\sum_{k=0}^2(S_\theta G)^k S_\theta$ and $\widehat H_a=H_{\rm LOS,a}+R K_\theta T_a$. No hard score-based Top-k or current native CSI enters the forward pass.

The independent scalar/block three-interaction check matched batched propagation exactly at the checked tone. The shared versus one-action-at-a-time render matched bitwise on the CPU case. Direct injection of $T_a-T_c$ agreed with subtraction of two rendered CSI tensors within $6.72\times10^{-21}$ absolute. A horizontal TX injection gave a distinct finite field. This verifies use of the polarized field representation. V/H cross-polar errors require native V/H supervision.

## Training and developmental comparison

The geometry was built on the training splits only. Full64 uses 8 independent training environments and 1 validation environment (48 and 6 states). Reduced uses 50 and 10 (300 and 60). The remaining 90 frozen states are from prior study test sets and stayed outside this experiment. Each prediction uses the exact archived mechanical endpoint data. Train the shared correction with Adam and $\mathcal L_{\rm CSI}+0.5\mathcal L_{\Delta H}$, with a relative control-energy stabilizer of $10^{-10}$ in the paired denominator. Model selection uses the validation objective. These are development results with one seed. Checkpoints, the 12 epoch logs, per-action metrics, archival hashes and score predictions are in the PNWO artifact directory.

Full64 validation is the same one group for model comparisons below. CSI and action metrics are medians. Phase is the median across states of the elementwise phase P95 (rad). MRT regret in this group is zero and pairwise preference is 1.0 for the retrieval and PNWO models shown. Those decisions have low discriminative power in one group.

| Model | CSI NMSE | ΔH NMSE | Phase P95, rad |
|---|---:|---:|---:|
| Old budgeted deterministic retrieval | .050898 | .207871 | 2.6500 |
| Old 100K proposal, eight candidates/link | .058424 | .249532 | 2.6510 |
| Old 1M proposal, eight candidates/link | .059421 | .276764 | 2.6523 |
| Frozen Direct CSI 100K | .662695 | 2.424829 | 2.9598 |
| Frozen Direct CSI 1M | .188701 | 15.988703 | 2.8790 |
| PNWO executable LOS | .18807949 | .584675 | 2.8563 |
| PNWO physics, 16 patches, three interactions | .18807967 | .584742 | 2.8561 |
| PNWO learned, same representation | .18807972 | .584126 | 2.8560 |
| PNWO learned, same support and 106K parameters | .18807999 | .584113 | 2.8561 |
| PNWO physics, 32 patches and three angular modes | .18807895 | .584767 | 2.8561 |
| PNWO learned, same denser representation | .18807540 | .584040 | 2.8561 |

Direct validation reused the verified L40 weight files and original feature transform. At fixed 16-patch support, the one-angular-mode physical/learned ΔH medians were .584727/.584163. The second angular mode has little measured effect at this spatial resolution. On the 16-patch geometry, the correction achieves an absolute ΔH NMSE decrease of .000615, while median absolute CSI is effectively unchanged. The dense geometry and angular variant gives a decrease of .000727 against its own physical baseline. Expanding only the shared correction from 4,496 to 106,128 parameters changed the validation ΔH median by another .000014, with no meaningful change in absolute CSI. This experiment points to limited wave support at these settings. The strongest old deterministic method remains substantially more accurate. The median held-out action phase P95 is .01321 rad for the 16-patch physical model and .01326 rad for its learned version. Turning off propagation phase raises CSI NMSE to 2.005 and ΔH NMSE to 1.013. Removing off-diagonal angular/polarimetric coupling gives .188079/.584535. These are inference ablations of the fitted weights. Shared environment parity is an algebraic and execution check. Making a separate copy of the same environment for every action gives the same prediction.

On Reduced, physics/learned medians are both .42594 absolute and 1.0 action NMSE. The learned top action matches within tolerance for 4/10 validation groups, the same as its physical baseline, with median regret .000414 bit/s/Hz. The archived budgeted deterministic median is .42648/1.0, regret .001253 bit/s/Hz. This difference in regret comes from the PNWO physical geometry at the tested operating point; it does not isolate a learning effect. The tiny predicted action energy on several groups merits direct-solver comparison of individual links.

The three-order paths are executable but the median order-2 and order-3 contribution energies relative to CSI were $1.76\times10^{-15}$ and $5.92\times10^{-21}$ across the 16-patch Full64 development groups. At 32 patches these became $5.92\times10^{-11}$ and $8.77\times10^{-15}$. Prediction on the Full64 validation group was identical with Actor scattering suppressed and direct occlusion retained. The coverage audit found zero visible transmit legs onto the sampled Actor apertures in the Full64 validation Control and zero admitted two-interaction Actor edges for the tested supports. The Reduced Actor removal did change phase and decisions. This demonstrates that the block affects predictions in some geometries. Accuracy on native vehicle-reflection poses is still unestablished. Prior native supports reproduced 29 and 85 actor-involved records from two cost poses. Those results identify real scattering missing from the current sparse aperture screens. Refining specular paired-angle channels and calibrated apertures on the same physical geometry is a higher priority than increasing MLP capacity.

The CPU training loops took 9.20 s for the 4,496-parameter Full64 model, 45.60 s for the denser 6,456-parameter Full64 variant, 8.30 s for the 106,128-parameter Full64 width ablation, and 6.43 s for Reduced. These durations include in-loop validation and exclude scene compilation, disk export and reporting. The current implementation precomputes geometry and fixed training field injection per physical group once. The optimizer only updates complex scattering parameters.

## Environment throughput

These Full64 timings use actual fresh legal branches from one frozen validation mechanical snapshot family. The worker consumes verified geometry/poses with no channel targets at inference and keeps $G,R$ on its Torch device across action chunks. Static compilation took 29.44 s on CPU. Setup including initial worker render took 1.58 s. Each fresh batch also includes 1.59–1.62 s of shared history. Transport uses eight actions per worker request and returns complete complex128 CSI. With shared history already cached, the live single-action wall minus shared replay was .426 s. The separate precompiled serial-component estimate was .418 s.

| Legal actions | CPU wall, including shared replay (s) | Actions/s | Mechanics after shared history (s) | Geometry incl. visibility (s) | Worker wave math (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.048 | .488 | .324 | .050 | .022 |
| 8 | 4.609 | 1.736 | 2.651 | .068 | .167 |
| 32 | 13.473 | 2.375 | 10.889 | .134 | .462 |
| 128 | 51.151 | 2.502 | 46.110 | .367 | 1.531 |

The 128-action batch used 16 worker calls and returned 320 MiB. Round trips including rendering took 2.896 s. A separate full-pipeline run measured 51.734 s for the same batch size. Mechanics after shared history was about 90% of whole-batch wall. The archived older L40 retrieval method took 92.551 s for 128 warm legal actions with .301 s median geometry/action and .326 s median mechanics/action, at a different field accuracy and execution protocol. The 51.151 s PNWO CPU result demonstrates smaller measured wall/geometry costs for the new representation in this experiment. An equal-fidelity speedup, CUDA latency and memory use, and a defensible native fallback rate remain unmeasured for PNWO. A million serialized interactions at the measured batch throughput would take about 4.7 days. Priority for throughput is snapshot-backed mechanical branching, parallel unchanged-history branches and resident GPU fields, with identical collision and velocity checks. [Archived L40 run](l40-formal-results.md)

## Next data and contribution criteria

A finite 1M/2M check now has a dedicated offline comparison against the archived 500K solves, with full path SHA verification and coherent slot attribution. Both groups use the same seeds and three physical members. Use one GPU for 24 additional states, only once. If the higher budgets still disagree in propagation support and action curves, inspect path birth and per-link cancellation at those poses. Keep stability strata rather than collapsing the traces or enlarging the dataset under an unknown reference error.

A first 2,000-state layout is 250 disjoint environment groups of eight actions. Allocate 160 Full64 groups (1,280 states) and 90 Reduced groups (720 states). Stratify the groups by static route region, vehicle and body visibility, sustained specular links and strong cancellation. Hold out entire route/spatial blocks and actuator sectors, with about 70/15/15% of groups per scale and a fresh fixed final test. Include a documented set of new polarized V/H groups with high-value vehicle reflection. After reference admission, a 500K-only estimate based on 17.16 s Full64 and 1.10 s Reduced is 6.32 single-L40 GPU hours, plus startup, mechanics, export variation and any higher-budget adjudication. Median 500K archive size was 1.114 MiB CSI and 1.229 MiB paths per Full64 state, and .0044/.0613 MiB for Reduced. Saving full paths for every state would give about 3.0 GiB of compressed channel/path files before metadata, raw scratch, HDF5 duplication, polarized cases and checkpoints. Near 10,000 states, the same mixture scales to about 31.6 GPU hours and 14.9 GiB compressed trace files under the same narrow assumptions. No data generation budget is committed here. Re-estimate on a stratified pilot before applying these numbers to a 1M/2M protocol or other propagation settings.

Train the 2,000-state pilot with the same propagation graph and compute budget in the learned and unlearned arms. Compare analytic near-specular angular transfer and geometry-adaptive apertures, then fit residual scattering only where label uncertainty is demonstrably smaller than the performance gap. Log operator norm, path-order energy, shadowing cases, V/H error and matched complex action and native MRT errors. Keep the original direct neural and budgeted retrieval comparisons. A 10,000-state follow-up needs evidence of resolvable improvements and a fresh calibration of the runtime budget.

Polarimetric propagation graphs already execute delay-dependent complex coupling and multiple scattering orders. WiNeRT and stochastic neural ray tracing already combine geometric propagation with learned interactions. Photon Splatting and nGRF encode directional radiation in spatial primitives. Neural Green-function and Maxwell neural solvers already learn physically structured maps, with published work on boundary-to-field operators and iterative preconditioning. Moving-vehicle digital twins and dynamic photon splatting address time-varying propagation. Candidate contributions here are exact legal 6DoF action sharing of the same complex operator, Actor-local updates, and preservation of complex action differences under bounded whole-environment latency. The present experiment establishes an executable forward model and a representation failure. It does not establish a neural advantage or a distinct publishable method. [Polarimetric propagation graphs](https://doi.org/10.1109/TAP.2019.2925128) · [WiNeRT](https://mlanthology.org/iclr/2023/orekondy2023iclr-winert/) · [Stochastic neural ray tracing](https://proceedings.mlr.press/v306/bu26d.html) · [Photon Splatting](https://gecao.github.io/photon-splatting.github.io/) · [nGRF](https://arxiv.org/html/2508.11668) · [Learning Green's functions](https://arxiv.org/abs/2204.12789) · [Deep Maxwell solvers](https://arxiv.org/abs/2509.03622) · [Dynamic photon splatting](https://2026.apsursi.org/view_paper.php?PaperNum=2268)

## Reproduce the development run

The numerical operator checks ran on both scales. Sixteen existing native-protocol, accelerated-wave and mechanics regression tests passed. The report directory includes the frozen input hashes, evaluated checkpoint hashes and benchmark run receipts. From the repository root, use an independent Torch environment. The following output directories are new.

```bash
S=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study
P="$S/pnwo"
T=/root/anaconda3/envs/pointnet_gpu/bin/python
OPENBLAS_NUM_THREADS=1 .venv-full/bin/python scripts/research/pnwo_geometry.py \
  --scale full64 --out "$P/full64-geometry-replay"
"$T" scripts/research/pnwo_wave.py fit --device cpu --threads 6 --modes 2 \
  --epochs 12 --seed 1337 --geometry "$P/full64-geometry-replay" --out "$P/full64-fit-replay"
OPENBLAS_NUM_THREADS=4 .venv-full/bin/python scripts/research/pnwo_evaluate.py \
  --geometry "$P/full64-geometry-replay" --fit "$P/full64-fit-replay" \
  --out "$P/full64-eval-replay.json" --include-direct
```

For the remaining real L40 measurements, use the already fitted checkpoint. The first two commands use no native RT and take no training steps. The last two are the additional finite-budget native diagnostic and its CPU analysis. Run that diagnostic only on an allocated GPU with the supplied bounds. The process wall cap is 30 minutes and the disk cap is 1 GiB. The allocator watermark is checked between solver calls, with an outer timeout for wall enforcement.

```bash
cd /root/project/WiWo-MA
S=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study
P="$S/pnwo"
T=/root/anaconda3/envs/pointnet_gpu/bin/python

CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/pnwo_wave.py verify \
  --device cuda:0 --threads 4 --geometry "$P/full64-geometry" \
  --fit "$P/full64-fit-cpu-v1" --out "$P/full64-verification-l40-gpu0.json"

CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-full/bin/python scripts/research/pnwo_live.py \
  --tensor-python "$T" --device cuda:0 --threads 6 --chunk 8 \
  --geometry "$P/full64-geometry" --fit "$P/full64-fit-cpu-v1" \
  --out "$P/full64-live-l40-gpu0.json"

CUDA_VISIBLE_DEVICES=0 timeout -k 30s 1800s \
  .venv-full/bin/python scripts/research/pnwo_reference.py extend \
  --out "$P/reference-l40-1m2m" --max-seconds 1800 \
  --disk-mib 1024 --allocator-mib 32768

.venv-full/bin/python scripts/research/pnwo_reference.py compare-extension \
  --archive "$S/convergence-l40" --from-run "$P/reference-l40-1m2m" \
  --out "$P/reference-l40-1m2m-comparison.json"
```
