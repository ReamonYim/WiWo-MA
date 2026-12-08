# 5. Physical wave transport implementation and results

The implemented V3 operation is an **offline diagnostic** in `analysis.py`, together with the native export protocol and strict provenance checks. It permits a first decomposition of native errors as soon as a worker run is returned. No online atlas model has been implemented or measured. Stage 3 follows independent native measurements of path persistence and stability.

For carrier-included anchor coefficient `a_q` and unaligned anchor delay `τ_q`, the offline matched-ray length diagnostic evaluates

```text
Δτ = (L_query − L_anchor) / c
H_q(ν) = a_q exp(−i 2π f_c Δτ) exp(−i 2π ν (τ_q + Δτ)).
```

The spreading variant multiplies the contribution by `L_anchor/L_query`. This isolates one known effect and does not impose a scalar gain ratio as a model of rotated or cross-polarized responses. Paths are added coherently in their actual port channels. Antenna and material rotation would require the full directional/polarimetric fields and stable definitions of finite surfaces. Anchor entries that are zero in a polarization channel cannot generate a reliably calibrated nonzero output using scalar ratios. Those cases motivate a physically computed Jones operator rather than gain division.

The phase test of the diagnostic uses one in-memory deterministic complex ray, and verifies that the carrier phase is not added twice. The path-matching test verifies reversed slot order, a triangle switch, duplicates and an unresolved near tie. These are software verification inputs. No mirrored or other synthetic training labels were written. The V3 main experiment still has no measured B2/B3 accuracy or runtime. Direct neural, learned evolution and learned innovation should only run once the native evidence defines a stable residual that changes decisions.
