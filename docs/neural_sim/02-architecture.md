# Physical architecture

```mermaid
flowchart LR
    A[State snapshot and legal action] --> B[WiWo-MA mechanical engine]
    B --> C[Exact port coordinates and poses]
    C --> D[Static BVH and current actor geometry]
    D --> E[LOS and finite specular path candidates]
    E --> F[Pose-dependent vector antenna fields and ITU slab interactions]
    E --> G[Shared complex interaction network]
    F --> H[Frequency-dependent coherent synthesis]
    G --> H
    H --> I[Complex CSI and valid RX mask]
    J[Sionna RT or controlled geometric reference] --> K[Offline supervised loss]
    I --> K
```

**A. Physical state.** The platform owns the mechanical transition, including its control grid, workspace, actuator limits, panel collisions and configured actor trajectories. The exact transform is (p_{i,m}=p_i+R_i r_{i,m}). Phase uses the final Float32 port coordinates supplied by the platform to the SDK, evaluated in Float64. The simulator keeps the original state schema and a branchable mechanical snapshot. A known actor observation corrects the endpoint OBB and ray visibility. Collision checks between endpoints still use the configured trajectory.

**B. Geometry and interactions.** A static CPU BVH answers segment queries. Current actor boxes are rebuilt from their moving vertices. Mesh candidates use finite triangle extents and image-source construction, with each segment checked for visibility. Large maps also use a bounded nearest-triangle shortlist. Reflection features include normal, directions, interaction point, path excess length and actual material parameters. The shared MLP predicts one complex weight per candidate link interaction. B1 applies this residual to retained second-order paths. The `surface` variant also learns local first-surface corrections at valid hit points, while maintaining the analytic first-bounce term. This is the first local surface experiment. A graph with message passing over independent surface patches remains open.

**C. Wave propagation.** At each interaction, decompose the Cartesian electric field into the incident TE/TM frame, multiply by the slab response, and reconstruct in the outgoing frame. The permittivity convention is (\epsilon_c=\epsilon_r-j\sigma/(2\pi f_c\epsilon_0)). XML thickness and scattering coefficient are used when present. Default thickness is 0.1 m for static ITU material and 0.01 m for platform actors. The formula uses the finite slab in ITU-R P.2040-4, including internal reflection. The antenna field rotates the SDK pattern and polarization basis into world coordinates and projects onto the receive field. Supported patterns are iso, dipole, half-wave dipole and TR 38.901. V, H, VH and cross use SDK model 2 and SDK port order.

For link (i), visible geometrically valid path (q), and offset ν, the basis is

```text
B_iq(ν) = c/(4π f_c L_iq) · Jones_iq(f_c) · exp[-j 2π (f_c + ν)L_iq/c]
H_i(ν)  = Σ_q∈LOS,order1 B_iq(ν) + Σ_q∈learned z_iq B_iq(ν)
```

The SDK computes material and amplitude factors at the scene carrier. Its `Paths.cir` includes the carrier phasor, then `Paths.cfr` uses only baseband offsets. The formula above uses a pre-carrier basis gain with one absolute-frequency phase factor. Passing absolute frequencies into the SDK CFR interface would repeat carrier phase. There is no channel normalization or delay alignment. The analytical calculation matches these conventions by source inspection. The LLVM-dependent tests check actual numerical parity separately. [Sionna RT source](https://github.com/NVlabs/sionna-rt/tree/v2.2.0/src/sionna/rt)

| Source | Quantities |
|---|---|
| Runtime configuration and world state | Port phase centers, rotation and slant, antenna pattern, frequency grid, region geometry, actor trajectories and ITU definitions |
| Explicit forward computation | LOS, finite specular reflections, loss, propagation phase and receive polarization projection |
| Learned | Effective complex path weight conditional on endpoint and interaction features |
| Training labels only | Complex CSI, native path summaries and elapsed time |
| Unknown | Actual roughness and compositional accuracy, diffuse/diffracted/transmitted fields, cross-carrier calibration, learned uncertainty calibration and cross-scene accuracy |

The per-link shared head supports variable port counts and a variable number of offsets for the physical variants. Direct heads are trained for a fixed frequency grid. Padding is set to zero with a separate RX mask. The model coefficients are differentiable. Hard visibility and geometry selection are not used as differentiable controls. Candidate delays are forecast geometry, independent of RT path evidence.
