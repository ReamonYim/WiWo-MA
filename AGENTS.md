# WiWo-MA repository guidance

The first stage is a high-fidelity dynamic MA/6DMA platform and a validated, zero-online-RT accelerator. The latest frozen work is SS-NAES V3. Accelerator acceptance remains open. Architecture, training and decision algorithms for Wireless World Action Model require first-stage acceptance and explicit user authorization.

Use `src/wiwo_ma/platform/` for the physical platform, `configs/platform/` for control and radio configurations, `scripts/research/` for historical experiments, and `scripts/setup/wiwo` for portable operations. Keep native RT and PyTorch environments separate. Select them with `WIWO_RT_PYTHON` and `WIWO_TORCH_PYTHON`. Select the GPU explicitly with `WIWO_GPU`. Native capture must pass the existing resource approval workflow. A historical admission receipt documents its original run.

Town02 Full64 uses 16 panels, 64 physical TX, 40 one-port UEs, 64 subcarriers at 2.8 GHz, 30 kHz spacing, 100K seed 42, LOS plus up to three specular interactions. Preserve 10 ms mechanics, 100 ms control, normal vehicle speed and exact constraints. Separate Raw100K, Raw200K, certified partial fields and unresolved contributions. Retain FP64 phase and original parity thresholds. Avoid target CSI or future CIR as online inputs.

Keep all original data, frozen weights, source hashes and acceptance receipts. Keep sealed data outside training and selection. Store new work separately. Report actual scope, backend, elapsed GPU and wall time, misses and failures. Avoid fictitious experiments, unapproved public redistribution, scale reduction, and undirected data growth. Distinguish smoke tests, replay using restored assets and fresh scientific reproduction.

[Status](docs/research-status.md) · [Handoff](docs/research-handoff.md) · [Migration](docs/server-migration.md) · [Limits](docs/known-limitations.md)
