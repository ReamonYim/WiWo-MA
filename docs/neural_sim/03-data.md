# Data and current server audit

Town02 imports read successfully from the supplied resource package. The strict XML contains 6,085 shapes and 3,268,710 triangles in the browser capture. Its brick, concrete, wood, glass and metal bindings come from five built-in Sionna ITU models. The rule audit identifies 395 changes and 5,677 unchanged unverified assignments. The external package contains 53 vehicle CSV files. The current full preset uses one road trace to initialize new bounded UE trajectories. It contains zero active vehicles. The historical Munich Full401 and Small401 entries in the frozen data catalog do not point to accessible HDF5 files in this workspace. The 20/401 and 9/401 validation counts remain historical.

The platform CUDA backend requires pinned Sionna RT and a working CUDA runtime. In this execution environment `nvidia-smi` fails and no `/dev/nvidia*` exists. The installed LLVM shared library is version 12 and Dr.Jit 1.5.0 rejects versions below 15. The separate CPU Sionna oracle has its own entry point. No CUDA runtime work or GPU label generation was performed here.

## Paired Pilot

The controlled finite wall and ground scene uses two 2-element movable panels with VH polarization (8 TX ports) and two UEs with one or two physical RX elements and crossed polarization (2 and 4 valid RX ports). A translated and rotated metal actor changes visibility and reflection. The frequency grid has 16 tones, 12.5 MHz spacing and a 3.5 GHz carrier. This deliberately wider grid helps inspect delay consistency in the wall experiment. It is outside Town02's 1.92 MHz pilot bandwidth.

A group has six candidates: control, mm translation, cm translation, small angle, larger angle, and a mixed or joint command. Every candidate starts from the same snapshot, uses the platform mechanical engine and settles by 0.8 s. At that instant, actor vertices and RX coordinates must match exactly across branches. The generator balances uniform, scrambled Sobol, and targeted low-clearance actor placement across groups. The last scheme uses geometry and scheduled crossing conditions without querying RT results. All splits are at the group level:

| Group split | Groups | Intervention or context |
|---|---:|---|
| Train | 24 | Independent initial poses, UE positions and actor motions |
| Validation | 5 | Independent groups, used for checkpoint selection |
| Unseen action | 5 | New amplitude, and Y/Z rather than X translation |
| Unseen pose | 5 | Initial Y-offset interval disjoint from training |
| Unseen UE | 5 | Disjoint RX X-offset interval at initialization |
| Unseen trajectory | 5 | Opposing UE and actor motion directions |
| Blockage | 5 | Held-out offset and actor heading distribution |
| Joint | 5 | A two-panel command absent from training |

This is 59 contexts, 354 labeled states, and 150 action/control differences in the test sets. “Blockage” is a held-out placement family. It is not a proof that every action crosses an occlusion boundary. Each training row stores true targets, settled physical state, CSI, validity mask and path count/LOS summary. No snapshot times are randomly split across train and test. Active sampling and learning curves over independent budgets remain open.

The label field is explicit. `sionna_cpu` calls the actual SDK PathSolver and uses its raw per-port CFR. `image_reference` enumerates up to third-order finite specular image paths with the same underlying wave formulas as the model. It supports engineering comparisons and can confirm the forward/gradient pipeline. Shared physics makes it biased as an accuracy reference for AC-NES. It cannot stand in for native Sionna validation.

## Resource estimate

Raw complex64 Full64 costs 1,310,720 bytes per state. A thousand states are 1.22 GiB of raw CSI before metadata and paths. Three thousand are 3.66 GiB. Dynamic vertices, complete path receipts and peak GPU allocation depend on the actual SDK configuration. They are not inferable from the CSI tensor. No current Town02 full RT time, peak VRAM or path throughput has been measured.

Start the actual Town02 budget with **12 states**. Use two small-array LOS/reflector calibration poses, four Town02 states at reduced link count, and six Full64 states with selected pose/actor variations. Measure and separate scene load, actor/BVH update, solve and export, and count SDK calls, path bytes, peak VRAM and CPU RSS. Preserve paired endpoints. If pilot cost is acceptable, spend a second grant on ~40 independent groups rather than consecutive frames. Example budget rules after measurement: (T_{m pilot}=T_{m setup}+N,p95(t_{m state})) plus explicit timeout slack, and bytes projected from the measured 95th percentile per-state output. No GPU hours are committed before a working device and explicit authorization.

The comparison network has roughly 5k parameters. Float64 parameters, two Adam buffers and gradients occupy under 0.2 MiB per model. Feature arrays and wave bases dominate CPU memory. For Full64 a single output is 2.5 MiB in complex128. Eight candidate responses for all 64 tones occupy approximately 20 MiB per state before temporary arrays. Current network training and the measured benchmark are CPU only.
