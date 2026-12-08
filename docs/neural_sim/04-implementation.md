# Implementation and reproduction

The research code lives under `src/wiwo_ma/neural_sim/`. It uses packages already pinned by the project. The native CUDA solver, existing UI, platform configs and historical labels have their original files.

| Component | Entry point |
|---|---|
| Mechanical branches, model loading, inference and partial observations | `simulator.NeuralSimulator` |
| Static BVH, actual actor geometry and finite reflection candidates | `geometry.Geometry`, `operators.PhysicalOperators` |
| Pattern, polarization, slab material and coherent OFDM | `wave` |
| Shared-link baselines, learned interaction and CPU backpropagation | `model.ChannelModel` |
| Dataset generation, labels and train/test protocol | `pilot`, `oracle.SionnaCPUOracle`, `experiment` |

The commands below use `artifacts/neural_sim/` for generated files. The image-method run uses a third-order geometric reference and independently generated legal candidate groups. To generate new labels from Sionna use the second command block once LLVM is available. The outputs are in the private workspace.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=.venv-full/bin/python
$PY -m wiwo_ma.neural_sim generate --labels image_reference \
  --output artifacts/neural_sim/image-repro.h5
$PY -m wiwo_ma.neural_sim train --data artifacts/neural_sim/image-repro.h5 \
  --out artifacts/neural_sim/image-repro
$PY -m wiwo_ma.neural_sim rollout --data artifacts/neural_sim/image-repro.h5 \
  --checkpoint artifacts/neural_sim/image-repro/ac_nes.npz --split test_joint
$PY -m wiwo_ma.neural_sim evaluate --data artifacts/neural_sim/image-repro.h5 \
  --checkpoint artifacts/neural_sim/image-repro/ac_nes.npz
$PY -m pytest tests/neural_sim -q
```

```bash
# Set this to an LLVM >=15 library installed for the host. Conda env example:
export DRJIT_LIBLLVM_PATH="$PWD/.envs/neural-llvm/lib/libLLVM.so.18.1"
export CUDA_VISIBLE_DEVICES=-1
WIWO_TEST_LLVM=1 $PY -m pytest tests/neural_sim/test_sdk_oracle.py -q
$PY -m wiwo_ma.neural_sim generate --labels sionna_cpu \
  --output artifacts/neural_sim/sionna-pilot.h5
$PY -m wiwo_ma.neural_sim train --data artifacts/neural_sim/sionna-pilot.h5 \
  --out artifacts/neural_sim/sionna-pilot
```

Check the library filename in the environment before running. The SDK tests compare LOS and first-order reflection against the pinned native implementation and preserve its phase convention. These comparisons require an available LLVM backend. `inspect-native` verifies and reports the first frame of an existing platform HDF5. A contiguous historical dataset is useful for channel fidelity and latency but requires matched interventions for the causal comparison.

```python
from wiwo_ma.neural_sim import NeuralSimulator

engine = NeuralSimulator("artifacts/neural_sim/image-study-v1/ac_nes.npz")
state = engine.reset(configuration)
next_state = engine.step(state, legal_action, duration_s=0.8)
channel = engine.predict_channel(next_state)
hypotheses = engine.evaluate_actions(state, candidate_actions, duration_s=0.8)
limited = engine.evaluate_actions(
    state, candidate_actions, duration_s=0.8, port_selection=(0, 0, slice(None), 0)
)
```

An action is the existing platform command or a joint list of commands. The frequency grid takes baseband offsets in Hz. `H` is indexed by UE, padded RX port, TX port and subcarrier. `rx_valid` and `geometric_LOS` expose valid measurement and geometric visibility status. `uncertainty=None` records the absence of a calibrated uncertainty estimate. Independent branch queries currently loop over candidates, with each state vectorized across links and frequencies. A restricted observation returns selected ports instead of full H. Environment and model supervision remain independent of the planner interface.

The default comparison uses 24 epochs of single-thread CPU training, one seed, a roughly 5k-parameter shared MLP and validation-only checkpoint selection. Absolute and paired losses use link-state energy, with the training pair denominator floored at (10^{-5}) of control energy. Test pairs below (10^{-10}) relative energy are counted separately. Checkpoints store weights, radio compatibility, carrier/offset conventions and the training dataset hash. No pickle is used.
