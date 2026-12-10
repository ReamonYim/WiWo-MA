# 新服务器迁移

需要 Linux、Git、GNU tar、zstd、可执行的 Python 3.11 与 3.10，以及具备 CUDA 和 OptiX 驱动接口的 NVIDIA GPU。原生 RT 与 PyTorch 使用独立环境。原服务器使用 Ubuntu 20.04、四张 L40 和 580.178.04 驱动。版本记录、CUDA wheel 与 Python 大版本见 [环境清单](../manifests/environment.json)。为完整恢复预留至少 60 GiB 给解包和传输，Python 环境和 pip 缓存另外留足空间。

## 1. 取得研究快照

```bash
nvidia-smi
git clone https://github.com/ReamonYim/WiWo-MA.git
cd WiWo-MA
git checkout --detach research-ssnaes-v3-20261209-r2
```

归档目录还提供与快照匹配的 Git bundle 时，可以离线执行 `git clone /path/to/WiWo-MA.bundle WiWo-MA`，然后检出回执中的 SHA。以实际回执中的分支、提交和 tag 状态为准。

## 2. 安装或选择环境

```bash
scripts/setup/bootstrap.sh
```

有兼容环境时，可设置 `WIWO_RT_PYTHON=/path/to/rt/bin/python` 和 `WIWO_TORCH_PYTHON=/path/to/torch/bin/python`，再运行 `scripts/setup/bootstrap.sh --reuse`。创建新环境时，可以指定 `WIWO_RT_BASE` 和 `WIWO_TORCH_BASE`。安装脚本检查两套依赖并打印运行诊断。现有驱动和系统 CUDA 保持原样。

## 3. 取得私有资产

公开 Git 含源码、配置、报告和清单。Town02、派生传播表、权重、原生 CSI/CIR、历史日志及封存数据经授权私下传输。将实际迁移回执指定的 `private/` 目录复制到目标机器。拥有源服务器 SSH 访问时，可用 `rsync -avP SOURCE_HOST:/path/to/private/ /path/to/private/` 断点续传。使用同一归档的 `SHA256SUMS` 校验压缩分卷。`archive-index.json` 记录解压大小和每个文件的 SHA-256。[报告资产索引](../manifests/research-doc-links.json)给出历史报告所链接的归档分卷和文件哈希。

| 档位 | 分卷 | 压缩 / 解压（十进制 GB） | 功能 |
|---|---|---:|---|
| `core` | core | 0.263 / 0.685 | 授权 Town02 源与已导入场景、真实车体和城市场景 BVH、支持当前确定性快速读出的基础冻结表 |
| `research` | core、research | 6.475 / 10.450 | 历史主要神经算子、DC-NWFS V1–V4、SS-NAES V1–V3、训练权重、锚点、主要数据和结果 |
| `full` | 全部 | 16.232 / 27.296 | 另恢复 Corpus-504、Dynamic-144、历史诊断与剩余保留工件 |

```bash
scripts/setup/wiwo assets restore /path/to/private --profile full
scripts/setup/wiwo assets verify /path/to/private --profile full --volumes
scripts/setup/wiwo doctor
```

保留文件相对路径。恢复逐个核验 tar 成员并原子写入，匹配文件直接复用。冲突会中止，显式 `--repair` 保留被替换文件的带旧哈希备份。重跑同一命令继续。没有授权归档时，从原始提供者获得 Town02，使用 `WIWO_TOWN02_SOURCE` 指向目录并执行 `scripts/setup/wiwo platform` 相关命令。若需重新导入完整原包，运行下列命令。

```bash
"$WIWO_RT_PYTHON" -m wiwo_ma.platform.town02 import --source assets/_authorized_town02_source
"$WIWO_RT_PYTHON" -m wiwo_ma.platform.town02 status --require
"$WIWO_RT_PYTHON" -m wiwo_ma.platform.town02_materials check
```

使用 bootstrap 默认安装时，以上三个命令的解释器是 `.venv-full/bin/python`。另见 [场景校验与授权](town02.md)。

## 4. 从恢复的模型启动

```bash
.venv-full/bin/python -m pytest -q tests/platform
scripts/setup/wiwo preview --config configs/platform/town02_strict_itu_64tx_40ue.json --port 8080
```

浏览器通过 `http://127.0.0.1:8080` 或 SSH 端口转发访问。另一个终端可验证已训练 Full64 算子。

```bash
WIWO_GPU=0 scripts/setup/wiwo smoke --steps 100 --out .state/migration-smoke
WIWO_GPU=0 scripts/setup/wiwo reproduce ssnaes-v3 verify
```

Smoke 使用已恢复的 DC-NWFS V3 与 SS-NAES V1–V3 权重和传播资产，V3 连续执行合法动作生成完整复数 CSI。原生 RT GPU 单状态测试按现行 [GPU 授权流程](gpu-jobs.md) 为新的冻结作业准备授权，使用 Town02 Full64 配置和 `--frame-limit 1`。原生 HDF5 或导出 CIR 的生成按各研究入口的原协议，预览与迁移 smoke 不会触发 RT。

受历史 SHA 约束的脚本保持原始字节。迁移入口在 `scripts/.wiwo-research/` 写入可移植执行副本。原始报告的旧路径、授权和 SHA 保持历史语义。新服务器的缓存与实际授权由运行主机生成。全量采集历史协议仍可能要求四卡可用。 [复现范围](reproduction.md)

## 5. 接续科研

从 SS-NAES V3 的确定性恢复层和部分物理认证结果出发。保留 DC-NWFS、CIR 输运、SS-NAES V1/V2 失败结果和封存数据。当前剩余差距包括混合动态复场覆盖、10 ms ΔH、通信排序和真实端到端速度。 [研究交接](research-handoff.md) · [原始报告](scene_specific_action_evolution_v3/occlusion-recovery-coherent-field-v3.md)
