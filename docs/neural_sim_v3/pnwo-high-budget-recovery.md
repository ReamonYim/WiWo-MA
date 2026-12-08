# Resuming the 1M/2M native reference under the 32 GiB allocator limit

## Archived evidence

The six committed Full64 train states contain 96 original path shards and 79,440 CIR records. The hashes, 40×1×64×64 complex64 CSI, original physical snapshots and seed/budget configurations all verified. Their maximum relative CIR-to-CFR error was 3.16e-14 NMSE. The first 1M state took 45.00 s from a cold solver and the other five took 20.61–20.87 s. The recorded Dr.Jit process high-water mark is the same 20.42 GiB for all six. [Committed-state audit](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo/extension-1m2m-recovery-audit.json)

The interrupted first 2M Control has its native config and no path shard. The traceback reaches the first complete-path sink checkpoint, before the first NPZ is serialized. On the earlier 1M runs, the combined CFR and capture section took approximately 0.53–0.68 s per warm state and the path shards occupy about 1.23 MiB per state. The trace cannot separate the first 2M call's tracing peak, CFR/capture allocations and the cache left from 1M. Compressed disk size does not measure a device allocation.

The pinned deterministic generator allocates a dense candidate-hash array indexed by bounce, source ray and receiver. Its unrounded UInt64 size is 7.15 GiB at 2M rays per source, four sources, 40 receivers and depth three. The 1M equivalent is 3.58 GiB. Additional dense integer and prefix-sum arrays account for other allocations. Dr.Jit caches released buffers and its allocation watermark is a lifetime statistic for the allocator. The allocator's cache-flush warning does not by itself identify the stage that fails the local cap. [Sionna RT path solver](https://nvlabs.github.io/sionna/rt/api/paths_solvers.html) · [Dr.Jit allocation implementation](https://github.com/mitsuba-renderer/drjit-core/blob/master/src/malloc.cpp)

## Execution and equivalence

Each pending state uses a new Python/CUDA process. The existing four-source execution is attempted first. A worker logs the process-level watermark at scene initialization, immediately before PathSolver, before CFR, before full path capture and before and after cache release. A separate process-memory sample stream complements the allocator readings. Path tables continue to be streamed to disk per transmitter batch. After a batch has been serialized the worker drops CUDA and NumPy views, releases the previous sampler wavefront and flushes unused allocations. Checks apply at stage boundaries and a violating state cannot be committed. A native allocation between checkpoints can still exceed the threshold before it is observed. The process exits before the next state starts.

An allocator failure on an isolated 2M call can opt into source partitioning. Execution then uses two sources at a time inside each existing four-source sampling domain. The full 64 TX and 40 RX coordinates, receiver indices, phase convention, reflections, carrier, seeds, per-source ray and path cap and precision remain part of the same frozen configuration. Partitioning receivers would alter target indices and the identity hashes, and is excluded. The deterministic source hash tables and retained candidate prefix sums are per-source. Mitsuba's independent sampler initializes PCG32 with TEA of seed and wavefront lane, so the fallback explicitly preserves the global lane within each original four-source domain instead of reusing lane zero. [Mitsuba 3.9.1 PCG32 seed implementation](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/render/sampler.cpp)

For each group and seed, acceptance requires all of the following.

1. Compare the fallback RNG against native Mitsuba on original wavefront lane samples with the same random stream draws, including across evaluated loop iterations.
2. Compare two-source 1M execution against the newly acquired, four-source Full64 validation 1M Control for the same seed. Both 2M groups reuse this diagnostic. The six historic train acquisitions are never replayed.
3. Compare 2M two-source and one-source executions on the first pending state.
4. Require complex CSI pointwise agreement and NMSE ≤ 1e-12. Require the same complete ordered primitive/interaction path multiset and match all duplicate slots by reflection vertices, delay and complex coefficient.

The last two comparisons exercise actual emitted CSI and CIR. A four-source 2M result is unavailable if that execution fails. The acceptance record identifies the lower-budget four-source comparison and the high-budget two-width comparison explicitly. A failed check leaves the evidence under `.memory-attempts` and stops the campaign. Two-source data are unverified until the L40 checks run.

The campaign locks its original output directory. The parent validates full payloads and hashes before atomically publishing per-state and campaign receipts. Valid staged output can be reused after interruption. Diagnostic runs do not change existing committed results. The final comparison and convergence gate include each state's actual TX execution width and any partition validation receipts.
