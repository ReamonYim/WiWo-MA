# 3. N-WIF physical architecture

The current model is **V2-A with independent surface sites**. Its fitted complex directional operator is deliberately small. It is a geometric wave basis with a regularized, trainable interaction at each site. V2-B inter-site interactions and V2-C moving scattering sites are open experiments.

```mermaid
flowchart LR
    U[Legal action and timed actor update] --> M[PhysicalWorld advance]
    M --> P[World ports and antenna frames]
    D[Compiled surface sites and static BVH] --> G[Visibility and material operator]
    P --> G
    M --> G
    G --> F[TX and RX endpoint wave factors]
    F --> S[Learned complex site interaction]
    S --> H[Coherent sum with direct LOS]
    G --> H
```

For an actual platform port, `p = center + R @ local_port`. Pattern and cross-polarization vectors are evaluated in the updated antenna frame and projected into the propagation frame. Every visible endpoint leg uses `c/(4π f_c L) · exp(−i 2π (f_c + ν)L/c)`, with free-space spreading evaluated at carrier, exact geometric distance `L`, and OFDM offset `ν`. Its phase already includes the carrier. For comparison with SDK CIR, the reference coefficient at carrier would be rotated only by `exp(−i 2π ν τ)` to form the CFR. Native agreement is pending the calibration gate. The scalar radial kernel with a transversely projected polarization vector describes radiating fields. Near-field reactive terms, diffraction, volumetric coupling and frequency dispersion of the learned interaction are outside the current operator.

For each site, the geometry stores position, normal, two tangent axes, material index and an area weight. Known material terms enter the TX factor through an incidence-dependent TE/TM thin-slab reflection response using the configured material parameters. The fixed radio port polarizations are represented as vectors. For sites and endpoints in range, the model evaluates

```text
H(ν) = H_LOS(ν) + Σ_p G_R,p(ν) [A_p + cosθ_T B_p + cosθ_R C_p] G_T,p(ν).
```

`A`, `B` and `C` are learned complex 2×2 matrices in the site tangent basis. With 24 sites the fitted operator has 576 real parameters. This Jones-like tangent map is an effective interaction over the learned configuration. It carries no general guarantee of passivity, reciprocity or accuracy under changes to carrier, material recipes or geometry. A fixed physical quadrature sets a deterministic comparator. A finite-plane path-sequence cache is a separate and substantially stronger comparator on the image-method reference.

Offline compilation chooses sites from actual scene triangles with deterministic area-weighted, site-local sampling and constructs a static BVH. One scene-specific representation serves all queries. Online shared TX-site and RX-site factors are reused across links. Identical segment geometry can reuse static visibility. Dynamic triangles gate LOS and endpoint legs at the current actor pose. No test-state RT paths or CSI enter inference. Endpoint leg screening is still an online cost. In V2-A, a fixed site cannot in general follow the optically stationary reflection point as endpoints move, and cannot represent an independently moving inter-site bounce. That constraint is consistent with the observed failure on controlled multi-bounce data. A publishable V2-B test would require independent labels, actual path evidence learned only offline, a competitive cache baseline, and sufficient rank for the held-out motion region.

## World Model interface

This smoke example uses the controlled scene. The checkpoint has engineering labels and the scene compatibility hash prevents applying it to Town02.

```python
import numpy as np
from wiwo_ma.neural_sim.pilot import group_config, settings
from wiwo_ma.neural_sim_v2.simulator import NWaveSimulator
from wiwo_ma.platform.config import ROOT
from wiwo_ma.platform.physics import constrained_target

spec = settings(ROOT / "configs/neural_sim/pilot.json")
cfg = group_config(spec, "test_joint", 1, "sobol", np.full(9, 0.53))
weights = ROOT / "artifacts/neural_sim_v2/engineering-material/nwif-117.npz"
engine = NWaveSimulator(weights)
state = engine.reset(cfg)
move = constrained_target(cfg, "bs0", "panel0", [0.001, 0, 0], [0, 0, 0])
control, action = engine.batched_evaluate_actions(state, [[], [move]], duration_s=0.1)
next_state, full_channel = action
sample = engine.partial_observation(full_channel, (0, 0, slice(0, 2), slice(0, 4)))
```

`reset` loads configuration and fixed resources. `step` applies the inherited exact physical advance, and `predict_channel` queries the resulting pose without previous CSI. `evaluate_actions` and `batched_evaluate_actions` evaluate legal branches from one state. `partial_observation` returns only selected UE, RX, TX and tone indices and the corresponding validity masks. An optional observed actor pose checks endpoint clearance. Intermediate collision checks follow the configured trajectories. `uncertainty` is unavailable. The local 10-step replay verifies physical timestamps and direct-versus-step query equality. Native rollout backchecks, planner exploitation and RT fallback rate are **Unknown**.
