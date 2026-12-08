# 5. End-to-end efficiency and batch queries

## Matched controlled reflector workload

One CPU BLAS thread, the same legal current states and complex outputs with 8 TX ports, six active RX ports, and 16 frequencies. Latency includes geometry, physics and synthesis. The eight varied-pose timings are in `artifacts/neural_sim_v2/benchmark.json`.

| Query | Median |
|---|---:|
| V1 analytic two-bounce | 32.21 ms |
| V2-A with reuse, varying poses | 5.97 ms |
| V2-A with reuse disabled | 6.43 ms |
| V2-A repeated pose | 2.18 ms |

The varied-pose ratio of 5.40× compares algorithms on equal input size. The methods achieve very different errors, so the ratio is not a same-fidelity speedup. Approximate component medians were 1.72 ms static visibility, 0.95 ms dynamic visibility, 0.93 ms TX factor, 0.49 ms RX factor, 0.38 ms direct wave, 0.001 ms coefficient lookup, and 0.87 ms coherent synthesis. Medians do not add exactly, and other packing and setup is included in the total. The small benchmark peak process RSS was 131 MiB. Offline controlled fit used 2,112 bytes of fixed site arrays and 576 fitted real coefficients; across seeds, preparing offline geometry for the training run took approximately 1.5 s, interaction fit and validation 9.9–10.4 s, and the direct neural comparator 2.1–2.2 s. Training-process RSS peaked at approximately 379 MiB. Native supervision time was not measured.

| Distinct legal candidates | Batch total | Candidates/sec | Mechanical advance median | Full branch median |
|---:|---:|---:|---:|---:|
| 8 | 0.569 s | 14.1 | 67.3 ms | 72.2 ms |
| 32 | 2.189 s | 14.6 | 66.3 ms | 71.0 ms |
| 128 | 8.752 s | 14.6 | 64.6 ms | 69.3 ms |

Each branch advances 100 ms of physical time using the original substep collision and actuator checks. This is a one-step, potentially partial actuator move. The batch API shares RX endpoint factors at the same actor time. Branches run sequentially on the CPU. The benchmark reports variation in final port states and avoids benchmarking repeated actions. Mechanical advance dominates this small-scene candidate query. Changing the actuator horizon can change this ratio substantially.

## Dynamic Town02 Full64

The six-pose no-reuse parity benchmark uses the same 40 UEs, 64 TX ports, 64 tones, exact static and dynamic geometry, and physical V2 site coefficients. It casts 5,056 bounded static segments per query and enumerates zero reflection paths. NumPy BVH traversal took **1,057 ms** median and optional compiled traversal **110 ms**, a **9.6×** change in this proxy pipeline. The graph, actor time and wave factors were held fixed; all six poses had zero LOS disagreements and zero maximum complex-CSI difference at the reported precision. The C traversal is an implementation speedup. It does not measure a neural benefit. `city-visibility-parity.json` also records a 0.45 s layout conversion and approximately 251 MiB of compiled BVH storage. The process peak with both layouts was approximately 1.21 GiB.

In a separate run with unchanged-side segment reuse the physical query measured approximately 99 ms median. It spent 49.6 ms on static visibility, 20.1 ms on dynamic visibility, 6.8 ms on TX propagation, 4.3 ms on RX propagation, 10.3 ms on direct propagation and 6.4 ms on coherent synthesis. The earlier city run took approximately 30 s to build the BVH and 1.1 s to compile sites. These runs return complex `[40,1,64,64]` outputs. They are latency and parity tests without native accuracy labels or a learned Town02 field. Large-town candidate-bank throughput and a systematic UE/port scaling curve remain unmeasured.

A native-equivalent speedup and break-even query count are **Unknown**. Evaluate `C_offline/(C_RT−C_proxy)` only for workloads where equivalent fidelity is demonstrated and the proxy is faster. Include label generation, scene compilation and fitting in `C_offline`, and include mechanical advance and visibility in the interactive cost comparisons. No GPU test or peak VRAM observation was possible in the current device namespace.
