# AC-NES V3 | Physics-Grounded Neural Wave Transport

This milestone delivers a standalone CUDA capture worker, a vehicle material preflight, a lawful action protocol and an offline native-path analyzer. Native CUDA initialization remains blocked inside the development container. Consequently, native capture, the local transport comparison and the neural experiment have no V3 results yet.

1. [SDK runtime recovery and GPU launch](01-runtime.md)
2. [Town02 materials and moving actor](02-town02.md)
3. [Native MA wave evolution experiment](03-wave-evolution.md)
4. [Local wave representation feasibility](04-local-basis.md)
5. [Physical wave transport and verification status](05-transport.md)
6. The neural wave evolution report awaits evidence from native data.
7. [Efficiency and contribution assessment](07-efficiency.md)

The V1 and V2 records remain in [V1](../neural_sim/README.md) and [V2](../neural_sim_v2/README.md). V3 generates no image-method training data. Outputs, blocked runs and hashes are under `artifacts/neural_sim_v3/`.

## CPU-only verification

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PWD/.envs/python311/bin:$PATH"
.venv-full/bin/python -m pytest -q -rs tests/platform tests/neural_sim \
  tests/neural_sim_v2 tests/neural_sim_v3 tests/restricted --require-town02
```
