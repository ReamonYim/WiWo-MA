# Finite surface recovery and spectral compression

## Archived PNWO-V1 L40 validation

The original Full64 report is preserved as `full64-verification-l40-gpu1.json`. [The archival receipt](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo/l40-verification-receipt-gpu1.json) records the report hash and the full observations. CPU/CUDA maximum absolute CSI and action-difference errors were \(1.44743\times10^{-16}\) and \(2.45473\times10^{-17}\), respectively. Shared versus single and the explicit one-tone interaction order agreed exactly. Direct signed readout agreed within \(6.57815\times10^{-21}\). The archived shape is 6×40×64×64 with 20 visible graph edges. The V1 CUDA job was not repeated.

## Whole-mesh finite support

The new solver probes the existing static BVH of 3,238,070 triangles and the posed Actor mesh in both TX and RX directions. Rough, deterministic Fibonacci directions discover ordered plane interactions. Actor-targeted directions come from area-weighted samples of the real body mesh. The high-resolution run uses per-origin direction sets of 512, 2,048 and 8,192 plus 192 targeted Actor directions. It is a bounded geometry search.

Plane identities use material, static/Actor identity and discretized plane coordinates. A sampled triangle supplies a candidate plane. It need not be the actual hit triangle. For each actual TX/RX pair the solver first unfolds the prospective path on those planes. It then queries the *whole* mesh across each prospective hit, accepts only a compatible finite triangle, solves again on those actual triangles, and verifies visible open segments through the static and Actor BVHs. Disjoint coplanar pieces remain disjoint. The finite union therefore adds no surfaces across holes. The sampled plane sequence can still omit physically possible routes, and coincident surfaces near quantization boundaries are a limitation.

A local TE/TM cascade uses the exact incidences, native-calibrated slab and antenna laws, and a single unfolded spreading factor \(1/L\). Absolute phase is evaluated from total length. Multiple discovered plane aliases that resolve to the same link and ordered *actual* triangle chain are synthesized once in the geometry solver. Native records are analyzed at full multiplicity throughout.

The cache is keyed by unactuated BS anchor, RX coordinates, vehicle pose and search budgets. Current action poses and native CSI/path data do not enter discovery. After caching, precise TX/RX hits and visibility are still checked for the queried action. The warm repeat of the six-state validation geometry took 2.116 s versus 22.201 s cold. A single warm action took 1.661 s. Both cold/warm and singleton/grouped waveforms agreed exactly. These measurements start at the frozen effective antenna poses and exclude mechanical rollout. The CPU build took roughly 37 s in the initial run and high-budget preparation peaked around 1.6 GiB RSS.

## Coverage and coherent error

The study uses one frozen Full64 validation group and four frozen training groups. The additional cost poses are diagnostic only. It has not accessed the final test fold. Native support matching compares the physical link, interaction order, Actor positions in the sequence and every ordered hit vertex within 2 mm.

| Full64 validation Control | Frozen raw native rows | Geometrically matched, 2,048 directions | Geometrically matched, high-budget union |
|---|---:|---:|---:|
| Static first order | 6,853 | 2,672 (39.0%) | 3,957 (57.7%) |
| Static second order | 4,454 | 1,226 (27.5%) | 2,714 (60.9%) |
| Static third order | 730 | 0 | 33 (4.5%) |

The high-budget geometry channels contain 5,207 accepted second-order and 156 third-order modes over the shared unique TX states. On the two archived moving cost poses the same geometry discovers 411 and 502 Actor-involved modes, respectively. It does not geometrically match any of the 29 and 85 frozen native Actor records on those poses. Geometry-valid additional modes are evidence of new search coverage, with an unresolved correspondence to these native Actor ensembles.

| Full64 validation median against frozen 100K | CSI NMSE | Paired ΔH NMSE |
|---|---:|---:|
| Original deterministic multi-Anchor retrieval | .05090 | .20787 |
| V2 local 256 triangles | .21770 | .62577 |
| Finite union, 2,048 directions, all orders | .12293 | .41815 |
| Finite union, high-budget union, all orders | .10937 | .41703 |
| Same union, LOS and first order | .10465 | .33829 |

Extra geometric support substantially improves over V2. High orders increase ΔH error against the frozen native ensemble. On the archived same-geometry 500K subset of three action tags, the union's all-order errors are .11353/.66566 and its LOS+first-order errors are .11543/.63873. The single validation group and native budget sensitivity limit the strength of this comparison.

The coherent diagnostic preserves native raw CIR samples and accumulates disjoint signed terms for matched-field disagreement, omitted native field and additional geometry field. An additional split separates matched modes with one native record from modes with two or more. For the 100K Control, first-order matched singleton error energy is \(5.45\times10^{-9}\) relative to total native CSI, while the matched multi-record subset contributes .04847. The corresponding second-order values are \(4.17\times10^{-9}\) and \(4.85\times10^{-4}\). These are energies of signed complex *field differences* after summation. Interference terms and unmatched contributions are recorded separately.

At 100K, 682 first-order matched geometry modes had multiple native rows. All 682 buckets had the same ordered object, primitive and interaction IDs. Of those, 446 had complex coefficients and delays agreeing within the declared tolerances (relative coefficient error \(10^{-5}\), delay \(10^{-12}\) s). At 500K, the counts were 1,045 and 686. This identifies the dominant matched discrepancy and supports further physical auditing of these rows. It does not supply a defensible rule for deleting them. The 100K, 200K and 500K budgets were read from existing archives. No new native simulation entered this analysis.

## Learned frequency readout

Keep the newly solved geometric link, Jones amplitudes and carrier phase fixed. Define \(L_0\) as the shortest present finite mode per link. Evaluate a small number of exact centered frequency samples using excess lengths \(L-L_0\), apply a learned complex linear map, and restore the known \(L_0\) phase. The map starts from deterministic barycentric interpolation. Its correction is computed by ridge regression on centered absolute channels and action differences. It preserves the exact sampled nodes. Training uses only the 2,048-direction geometry on four training groups. The test below uses the denser high-budget geometry on the held validation group. This is compression of the **solved geometric operator**, with no fitting to native CSI.

| Readout over all orders | CSI NMSE to exact dense geometry | ΔH NMSE to exact dense geometry |
|---|---:|---:|
| Fixed polynomial, 4 tone anchors | \(1.70\times10^{-3}\) | \(7.53\times10^{-2}\) |
| Learned complex readout, 4 tone anchors | \(5.69\times10^{-6}\) | \(3.49\times10^{-5}\) |
| Learned complex readout, 8 tone anchors | \(2.52\times10^{-8}\) | \(1.46\times10^{-8}\) |

For the second/third order block by itself, the four-tone ΔH error is \(8.53\times10^{-4}\). Two tones are inadequate in this block. All-order CPU spectral synthesis plus readout was 48.4 ms for four tones versus 82.9 ms dense for the six states. This is a roughly 1.7× spectral-stage saving. Geometry still dominates overall latency. Against the native 100K ensemble, the four-tone method gives .10930 CSI NMSE and .41656 ΔH NMSE, close to dense geometry at .10937/.41703. Compression preserves the underlying field and its existing reference disagreement.

## Reproduction and new device check

The finite-union and native-protocol CPU suite passed ten tests, including independent first-hit checks and a disjoint-plane hole fixture. The new two/three-order packet passed independent NumPy/PyTorch CPU comparison. A separate device test below uses only the new high-order Jones cascade, its exact excess-delay phase and learned readout. It does not run ray discovery, reverse-engineer the original CUDA stack, or re-execute PNWO-V1. The CUDA instance of this new test has not been run in the development workspace.

~~~bash
cd /root/project/WiWo-MA
S=artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-high-order
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 \
  /root/anaconda3/envs/pointnet_gpu/bin/python scripts/research/pnwo_high_order_parity.py \
  --device cuda:0 \
  --packet "$S/mesh-8192-actor/validation/validation-000000.npz" \
  --readout "$S/frequency-readout-2048/higher_orders-readouts.npz" \
  --numpy-reference "$S/new-high-order-numpy-reference.npz" \
  --out "$S/new-high-order-l40-gpu1.json"
~~~

A new CPU run can use `pnwo_high_order_study.py --rays 512 2048 --train-groups 4` and a disjoint output directory. For denser support use `--rays 8192 --nested --actor-aims 192 --train-groups 0`. The compression and coherent diagnostics take an explicitly generated `--study` and their own `--out` paths. The spectral training can accept `--evaluation-study` to test against the denser validation packet. All fit weights, metrics and receipts are local research artifacts.
