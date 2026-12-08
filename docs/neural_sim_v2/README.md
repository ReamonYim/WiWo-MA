# AC-NES V2 | Neural Wave Interaction Field

V2 compiles a bounded set of surface sites and evaluates a learned complex interaction between explicit transmit and receive wave operators. The engineering experiment reduces online path search. It provides no demonstrated accuracy gain over the strongest deterministic cache. The native Sionna gate is blocked in the current container. The releases and artifacts under `neural_sim/` are the frozen V1 record.

![Controlled action error and CPU query timing. The city comparison measures traversal of the same proxy.](../../artifacts/neural_sim_v2/engineering-summary.png)

1. [SDK runtime and native calibration](01-sdk.md)
2. [Dynamic Town02 and propagation audit](02-town02.md)
3. [Physical architecture and World Model interface](03-architecture.md)
4. [Data, training and model comparison](04-results.md)
5. [End-to-end efficiency and batch queries](05-efficiency.md)
6. [Related work and contribution assessment](06-novelty.md)

## Reproduce the CPU experiment

From the repository root, use the platform’s existing `.venv-full` environment. A C compiler is needed for the optional compiled visibility backend. Run from a source checkout so the C source is available. Town02 checks require the [external map and vehicle resources](../neural_sim/03-data.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PWD/.envs/python311/bin:$PATH"
py=.venv-full/bin/python
v1=artifacts/neural_sim/pilot-image-v1-corrected.h5
v2=artifacts/neural_sim_v2
$py -m wiwo_ma.neural_sim_v2 vehicle
$py -m wiwo_ma.neural_sim_v2 build-visibility
$py -m wiwo_ma.neural_sim_v2 city-visibility-parity
$py -m wiwo_ma.neural_sim_v2 fit "$v1" --engineering-reference --out "$v2/engineering-repro"
$py -m wiwo_ma.neural_sim_v2 cached-baseline "$v1" --engineering-reference
$py -m wiwo_ma.neural_sim_v2 benchmark --checkpoint "$v2/engineering-repro/nwif-117.npz"
$py -m wiwo_ma.neural_sim_v2 rollout --checkpoint "$v2/engineering-repro/nwif-117.npz"
$py -m pytest tests/platform tests/neural_sim tests/neural_sim_v2 tests/restricted --require-town02
```

The numerical artifacts are under `artifacts/neural_sim_v2/`. Use the `engineering-material` checkpoints for this report. Their metadata records the shared-formula V1 label source and checks compatibility with the reference scene and radio settings.

## Run with native labels after calibration

The commands below require a successful CPU SDK gate. `city-native-gate` is an opt-in diagnostic with archived, partially unverified vehicle materials. `generate-native` creates a separate controlled-scene dataset and refuses to replace an existing HDF5 file.

```bash
$py -m wiwo_ma.neural_sim_v2 calibrate
$py -m wiwo_ma.neural_sim_v2 city-native-gate --accept-unverified-vehicle-bindings
$py -m wiwo_ma.neural_sim_v2 generate-native --out "$v2/native-pilot-1009.h5"
$py -m wiwo_ma.neural_sim_v2 fit "$v2/native-pilot-1009.h5" --out "$v2/native-fit-1009"
```
