# 2. Native MA wave evolution

At one native reflector geometry, the 18 baseline poses contain a frozen control, 16 nonzero interventions and one reverse restoration. The nine probes repeat control, +0.5 mm and +0.05° under the identical seed and budget, seed 43 at unchanged budget, and four times the ray budget at seed 42. **All nine** match all 16 spatial paths and have zero amplitude difference for matched complex CIR terms and zero absolute and relative CFR difference at the saved precision. This is experiment-local repeatability. It does not establish the stochastic floor of an urban scene or diffuse/diffracted propagation.

| Action | Relative squared native effect ||ΔH||² / ||H₀||² | Resolution in this experiment |
|---|---:|---|
| ±0.5 mm | 5.820e−4–5.829e−4 | Both above the observed floor; positive directly repeated under each probe |
| ±1 mm | 2.328e−3–2.329e−3 | Above control floor |
| ±5 mm | 5.764e−2–5.771e−2 | Above control floor |
| ±10 mm | 0.2236–0.2242 | Above control floor |
| ±30 mm | 1.4427–1.4543 | Above control floor |
| ±0.05° yaw | 8.668e−7–8.972e−7 | Both above the observed floor; positive directly repeated under each probe |
| ±3° yaw | 3.104e−3–3.191e−3 | Above control floor |
| Translation plus yaw | 0.2254 | Above control floor |
| Two panels | 0.3832 | Above control floor |
| Restore | 0 | Exact saved recovery; ΔH relative NMSE undefined |

Across every primary pose, path matching by physical link, ordered interactions, objects and geometric assignment finds **16/16 retained rays, zero births, zero losses and zero unresolved matches**. The four physical TX locations see one direct and three reflected rays each. The persistent rays carry 100% of incoherent path energy. Coherent reconstruction including those rays recovers the native action distinction, with no missing-path contribution. The offline partition explicitly computes matched-action minus matched-control plus unmatched-query minus unmatched-anchor, and records cross terms. This partition uses action oracle geometry diagnostically. The online comparison in report 3 uses only control information.

Reflection points move by approximately 0.279 mm for ±0.5 mm translation and 16.73 mm for ±30 mm translation. For ±0.05° yaw the maximum displacement of the measured reflection points is about 10–11 µm. The maximum joint-action displacement is 5.67 mm. The +0.5 mm geometric AoA/AoD changes reach roughly 6.3e−5 rad. The actual ray directions, lengths and per-polarization phase and gain residuals are in `ma-analysis.json`.

The ordered physics contrast uses finite anchor planes and current legal endpoint geometry. For +0.5 mm, ΔH error falls from **4.12e−6** with geometric phase alone to **1.93e−6** after geometric spreading, **3.61e−7** with changing directions and **2.41e−7** after material incidence. For +0.05° yaw, geometric phase and spreading leave **0.178** ΔH NMSE. The updated TR 38.901 gain lowers it to **1.43e−4** in this link; the independent polarization-basis contrast is negligible at the reported scale for these yaw-only poses. This does not imply a negligible polarization effect under pitch, roll or other links. For the two-panel action, angle-dependent material response reduces the final diagnostic error from **1.12e−7** to **1.67e−9** after explicit direction, pattern and polarization updates. Component increments interact coherently and are order dependent. Numerical tail effects remain prominent on the smallest rotations. Full per-action and port metrics are in `ma-attribution.json` and `ma-analysis.json`.
