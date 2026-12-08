# Physical wave operator for movable-array counterfactuals

## Evidence and design choice

The frozen independent comparisons are retrospective. The new
candidate-bank study excludes the query's own Control from its
training bank. Native support reconstruction uses train and
validation labels, together with two cost poses that predate the
frozen corpus. Neither diagnostic supplies a deployment predictor.

There are separable limits in the current approach.

1. **Score-dependent selection.** With access to native labels,
   the Full64 validation Oracle at eight slots/link improves
   CSI NMSE from 0.05090 to 0.01143 and action ΔH NMSE from 0.20787
   to 0.06619. The independent selections use native Action and
   Control separately. A coupled shared-mask optimization obtains
   0.01144 and 0.18567 on the same validation group. An imperfect
   ranking objective leaves headroom, and a rigid common mask
   introduces an objective trade-off. A larger score network
   alone cannot account for this. Freezing the saved 1M ranker's
   Control mask improves validation ΔH from .27676 to .21463.
   A joint complex-span fit reaches .05388 using the target actions
   directly, with coefficient P95 2,155. This supports restrained
   complex interaction learning and a tied Control/Action render.
2. **Propagation representation.** Real native supports, with
   re-solved geometry and independently computed complex fields,
   give median Full64 training CSI NMSE $7.87\times 10^{-6}$ and
   action ΔH NMSE 0.00369. Collapsing to one contribution for
   each ordered primitive identity degrades these to 0.0494 and
   0.0805. Geometry identity alone is too coarse for some coherent
   contributions. The native-support experiment measures
   reconstruction conditional on support availability.
3. **Birth and death of dynamic support.** The actor-local
   operator reconstructs 29 and 85 actor-involved records at
   their source poses and recovers no finite carry-over path in
   either direction. Both actor time and panel action change
   between the archived poses. Reflection points on a calibrated
   actor can be evaluated physically once the support is known.
   Finding new support remains an online problem.
4. **Sensitivity of the action objective and labels.** For
   Full64 training, 6 of 25 path-labelled actions pass the archive
   repeat floor yet fail the old model's $10^{-8}$ paired-loss
   gate. The remaining 19 are an upper count before the existing
   cache excludes unmatched native support. The sole Full64
   validation group has only one complete path-labelled Control.
   The old cross-entropy target normalizes on each state. It
   incorporates local coherent removal for some examples and
   lacks an explicit loss on the paired rendered fields.
   The cached 100k/200k experiment also shows that native path
   discovery can change significantly without physical motion.

The proposed first implementation keeps deterministic retrieval as
a deployable baseline, retains a physically computed direct term,
and learns a complex scattering operator on actual surfaces. Its
purpose is to replace much of the online search for interaction
sequences while permitting paths outside the fixed bank.

## Forward calculation

Let $s$ contain the scene and actor configuration. The mechanical
simulator supplies the exact element positions and orientations
$x_t(a), Q_t(a)$ for each legal action $a$. Static nodes sample
finite building patches. Actor nodes use local mesh coordinates,
and their positions and tangent bases receive the actor's rigid
transform from $s$. Each patch $i$ stores a local transverse
basis, material and quadrature weight $w_i$. Its angular channels
index a small set of incoming/outgoing directions. The unknown
field lives in these patch channels with explicit complex components
for two polarizations. The present corpus only identifies V-to-V
outputs. Claims about cross-polarized entries require additional
V/H measurements or a constrained physical prior.

For a directed connection from patch $j$ to patch $i$, let
$r_{ij}=\lVert p_i-p_j\rVert$, $\hat d_{ij}=(p_i-p_j)/r_{ij}$
and $V_{ij}(s)$ be a visibility gate. A radiative Green kernel
for the initial implementation is

$$
 G_{ij}(s,f)=
 V_{ij}(s) w_j
 \frac{e^{-\mathrm{i}2\pi f r_{ij}/c}}{4\pi r_{ij}}
 U_i^*(I-\hat d_{ij}\hat d_{ij}^{\mathsf T})U_j.
$$

$U_j,U_i$ express the corresponding local transverse wave bases.
Quadrature and basis normalization must be calibrated against the
finite-support implementation. Connections with near-singular
short separation require a near-field kernel or exclusion by a
validated discretization. The current Sionna specular dataset does
not supervise a full-wave near-field or coupling claim. For all
rendering, $f=f_c+f_{\mathrm{offset}}$ and propagation phase is
introduced once per edge.

At a patch, use a local scattering map $S_\theta(s,f)$ from
incoming to outgoing angular/polarimetric channels. Initialize its
specular sector from the calibrated slab TE/TM law. Parameterize
the learned part as a compact complex factorization $L_jD_jR_j^*$
with shared functions of local incident/outgoing directions,
surface frame, material and wavelength. This maps fields between
directions and can produce scattering sequences that were never
enumerated in the training bank. Reciprocity is enforced by tying
forward and reversed blocks with the appropriate basis transforms.
Spectral scaling and frequency smoothness are explicit
regularizers. A spectral constraint is a numerical stability
condition and does not by itself certify global electromagnetic
passivity.

Let $B_s(a,f)$ inject the true TX pattern and polarization at the
patches, let $R_s(f)$ read outgoing patch fields at the UE ports
with their patterns, and let $H_{\rm LOS}(s,a,f)$ be the verified
direct field. A depth-$K$ forward pass with the learned interaction
inside propagation is

$$
 X_s(a,f)=S_\theta B_s(a,f) + S_\theta G_s X_s(a,f),\qquad
 \widehat H_s(a,f)=H_{\rm LOS}
    +R_s\sum_{k=0}^{K}(S_\theta G_s)^kS_\theta B_s(a,f).
$$

The summation is evaluated as sparse complex message passing, not
an explicit matrix power. Start with finite $K$ and inspect
operator norms. If a certified exact specular block is added as a
separate baseline, train the learned block on the residual and
exclude analytically accounted support where its identity is
unambiguous. Measure the resulting residual ablation. Treat
numerical aliases experimentally with native-atom, consolidated
family and high-budget consensus targets. A merged family is not
assumed to preserve the complex field until verified.

When actors and receivers are fixed between Control and panel-only
actions, $G_s$, $R_s$ and $S_\theta$ are shared. Compute

$$
 \widehat{\Delta H}
 = \Delta H_{\rm LOS}
 + R_s\sum_{k=0}^{K}(S_\theta G_s)^kS_\theta
       \bigl[B_s(a,f)-B_s(c,f)\bigr].
$$

This gives exact forward consistency with subtraction of the two
teacher-free predictions under fixed operators. A moving actor
changes the affected graph blocks and visibility, and requires a
separate evaluation of those blocks at each physical pose. Scene
geometry determines topology. True visibility transitions are
permitted. Soft signed-distance gating can be tested near a
boundary against exact native visibility and must preserve
occlusion in the calibrated hard-visibility limit. Soft common
weights and physically continuous edge values are preferable to
learning a fresh hard Top-k decision for every millimetre action.
Keep frozen budgeted retrieval, common mask and continuous
interaction as separate ablations.

## Training, data, and throughput

Train with complex absolute and paired losses and an independent
native-rate ranking loss introduced only after field fidelity is
checked. A candidate loss is

$$
 \mathcal L =
 \frac{\lVert\widehat H-H\rVert_2^2}{\lVert H\rVert_2^2+\epsilon}
 +\alpha\,
 \frac{\lVert(\widehat H_a-\widehat H_c)-(H_a-H_c)\rVert_2^2}
 {\lVert H_a-H_c\rVert_2^2+\sigma_{\Delta,s}^2}
 +\beta\mathcal L_{\mathrm{rate}}.
$$

Estimate $\sigma_{\Delta,s}$ using repeated and higher-budget native
pairs. Do not equate weak actions with zeros. Report high- and
low-stability strata and run absolute, paired, and ranking
ablations. If the high-budget references disagree, withhold
confidence claims and use that group for uncertainty evaluation.

The first additional work is the bounded convergence trial with
three frozen groups and 63 planned solves. If it yields stable
reference strata and a feasible cost, use 24–48 action groups for a
development pilot. Stratify by static symmetry, visibility
transitions, static/vehicle mixing, and resolvable weak actions.
Use complete path supervision in these small calibration groups.
Reserve a separate validation set for method selection and at least
12 new, topology- and route-disjoint groups for the final comparison.
Those numbers are initial experimental design targets. Expand only
after a pilot estimates error, diversity and resource requirements.
The 504 existing states and their receipts stay frozen.

The L40 warm data shows where throughput is lost. Keep static
edges, matrices and common field buffers on the accelerator.
Cache common snapshots and batch the TX injection across panel
actions, subcarriers and receiver readout. Update actor-induced
edge blocks locally and overlap CPU visibility with GPU rendering
using separate buffers. Reuse conservative visibility certificates
only over their validated geometric interval. Keep the original
mechanical constraints, moving-mesh geometry and collision checks.
Benchmark compute, transfer, host orchestration, model memory and
full physical step with matched accuracy and physics. Multi-environment
throughput on shared read-only geometry is an experiment, independent
of the single-environment 1.38 actions/s already measured.

## Relation to prior work and contribution boundary

| Prior work | Established method and evaluation | Testable distinction here |
|---|---|---|
| WiNeRT and SNRFT | Neural ray interactions with geometric transport, explicitly constrained reflection/transmission in WiNeRT and stochastic composable interactions in SNRFT | Evaluate a shared surface-field operator on simultaneous panel counterfactuals and determine whether it avoids ray search while matching complex ΔH |
| NeWRF | Learns a measurement-conditioned radio field and uses coherent spatial synthesis and ray search to predict unvisited locations | Condition on exact legal array actions and moving Actor geometry while sharing the operator between paired queries |
| Photon Splatting | Surface-attached virtual sources with directional signatures and a fast receiver-angle renderer | Physically factor the two-polarization interaction across moving meshes and explicitly test paired action fields and ranking under independent native references |
| nGRF | Explicit Gaussian source modulations summed as complex fields with a learned MIMO contribution per primitive | Keep propagation phase and direction-dependent antenna projections in known operators, with learned local interactions passing complex field messages |
| RF inverse rendering | Separates emitter, geometry and material, with an RF BSDF and ray tracing over Gaussian primitives | Evaluate the operator at exact matched physical times and on legally perturbed Full64 array actions, using complex CSI, ΔH and end-to-end latency |
| Polarimetric propagation graphs and hybrid ray/graph models | Complex, delay- and polarization-dependent transfer matrices, multipath graph resolvents, and hybrid analytic paths already exist | Learn only the costly scattering coupling and validate action-conditioned operator sharing and support creation against controlled native pairs |
| Neural operators and MA field-response estimation | Function-to-function transfer and geometry-dependent MA search over shared path responses are established | Demonstrate whether a learned scattering operator extends beyond fixed response supports under changing 6DoF poses and moving actors |

The primary publications support the descriptions above. The
right-hand column specifies proposed tests, not priority claims.
[WiNeRT](https://openreview.net/pdf/6d23a255602a38d6d7163f16454dc1a88ad31db9.pdf) ·
[SNRFT](https://proceedings.mlr.press/v306/bu26d.html) ·
[NeWRF](https://arxiv.org/html/2403.03241) ·
[Photon Splatting](https://gecao.github.io/photon-splatting.github.io/) ·
[nGRF](https://arxiv.org/html/2508.11668) ·
[RF inverse rendering](https://arxiv.org/html/2604.07086v1) ·
[Polarimetric propagation graph](https://doi.org/10.1109/TAP.2019.2925128) ·
[Hybrid ray/graph propagation](https://doi.org/10.1109/TAP.2018.2878088) ·
[Neural Operator](https://arxiv.org/abs/2108.08481) ·
[MA wideband channel estimation](https://arxiv.org/abs/2409.19346)

The contribution currently supported by evidence is a legal-action
benchmark with a verified CUDA execution path and a factorized
diagnosis of discovery, multiplicity, geometry, and wave errors.
An independent neural-method claim depends on the new operator
improving stable held-out ΔH and native decisions over deterministic
baselines at matched whole-step latency. Its design is open to
rejection by the higher-budget reference experiment.
