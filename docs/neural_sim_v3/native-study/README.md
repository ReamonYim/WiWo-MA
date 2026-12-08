# AC-NES V3 | Native propagation study

The controlled movable-antenna experiment is already explained to high precision by cached physical transport. The Town02 witness reveals the harder problem. Dynamic visibility predicts most of the complex change on entry into shadow, while a fixed anchor does not recover propagation structure that was absent at that anchor. The current data motivate a selective path-retrieval experiment. They do not support training a city-scale neural propagation model.

1. [Native GPU data verification](01-verification.md)
2. [Native MA wave evolution](02-ma-evolution.md)
3. [Physical wave transport comparison](03-transport.md)
4. [Dynamic Town02 native propagation](04-town02.md)
5. [Learnable residual analysis](05-residual.md)
6. [Architecture proposal](06-architecture.md)
7. [Formal dataset and training plan](07-corpus.md)

Read-only numeric exports are under `artifacts/neural_sim_v3/formal-analysis/verified/`. The original Smoke, MA, Town02, V1 and V2 artifacts are retained. The final reports combine native measurements and diagnostic CPU predictions without using action-state paths as proxy inputs.

![Physical-transport action errors and native Town02 path counts](../../../artifacts/neural_sim_v3/formal-analysis/verified/native-propagation-summary.png)

To reproduce the readback on an empty output directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=artifacts/neural_sim_v3
o="$f/formal-analysis/replay"
.venv-full/bin/python scripts/research/nwt_transport_study.py --source "$f" --out "$o"
.venv-full/bin/python scripts/research/nwt_ma_attribution.py "$f/ma-gpu-formal" --out "$o/ma-attribution.json"
```
