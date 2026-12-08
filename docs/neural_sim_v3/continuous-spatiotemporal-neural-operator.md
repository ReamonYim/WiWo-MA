# WiWo-MA Continuous Spatio-Temporal Channel Operator v1

## 结论

- **去除了在线反射候选列表这一输入依赖。** CST-NO 从场景网格、材料摘要、天线与车辆物理状态得到连续 CFR。独立测试的 CSI NMSE 中位数为 0.420487，高于纯物理动态 Jones 的 0.249108，也略高于单直达物理基线的 0.415632，现有监督量还不足以恢复漏掉的反射场。
- **验证了有限的空间查询和同频带频率重采样。** 测试发射坐标与训练坐标分离，32 个未监督阵元可查询，由同一 CIR 生成的 64 和 95 点结果基本一致。全部 32 种测试朝向已出现在训练中，任意 3D 新位置、新朝向、新载频、宽带外推和未知未来 Actor 仍未验证。
- **完整 CPU 成本下降，精度没有保持。** 128 个合法动作的在线服务为 59.054 秒，历史动态 Jones 在相同轨迹、事件和动作生成规则下为 65.353 秒。两次独立运行的差值约为 9.6%。跨运行时间会受环境负载影响。端到端优势主要来自省去反射候选搜索。
- **时空分支尚未学会可靠的 Actor 演化。** 主模型的 Actor 链路出生与消失 F1 均为 0，动作 ΔH NMSE 接近 1。下文的时间实验基于查询时已有 Actor 物理状态和已知过去状态，无未来未知状态预测。

## 1. 审计和数据边界

冻结计划 SHA‑256 为 `3b58a0afda9f538446e5df78cdf40700bac36684cbf81ba258d5fc6633308791`。验证了 48 组 144 个状态的既有合并回执和三个 HDF5 哈希。Train、Validation、Test 分别为 72、36、36 个状态，来自 4、2、2 条完整轨迹。Straight 3 道路族归 Validation，Corner 3 归 Test。审计阶段 Test 只进行文件级哈希比对，未解码测试 CSI 或 CIR。模型和验证回执冻结后才建立 test 包。Train/Validation 已有的 108 个独立物理标签与对应 HDF5、轨迹、成组机械状态、事件时刻、CIR 路径标识和多重性相符。

| 项目 | 实际数据 |
|---|---|
| 原生 CSI | 每状态 `[40,1,64,64]` complex64，对应 UE、RX 极化端口、TX 极化端口、频点 |
| 模型输出 | `[A,40,N_TX,N_f]` complex64，导出对应原生单 RX 极化轴 |
| 原生 CIR | 每 TX 分块含 complex64 系数、float32 时延和三阶 float32 顶点，物体、三角形和交互类型为 uint32。审计样本的首块有 1,038 项。保留含相同物理标识的所有相干记录 |
| Radio | 2.8 GHz，64 × 30 kHz，标称带宽 1.92 MHz，原生频点区间为 −960 至 +930 kHz。TR38901/V 发射，iso/V 接收 |
| 坐标 | 米、Z 向上。Float32 SDK 原生天线坐标转 Float64 后计算传播距离，保存每个阵元的位置、朝向和面板索引 |
| 孔径 | 16 个 2×2 UPA，中心间距 53.534 mm，最远阵元对约 75.71 mm，图纸上的面板边长约 123.13 mm |
| 时间 | 物理时间戳、车辆位置、三维转动矩阵、平动和角速度、碰撞外包、真实部件网格。每次 Control 和两种 Action 共享时刻 |
| 场景材料 | Town02 移动场景的三维三角网格和逐表面材料。车辆使用已归档的名义部件电磁参数 |
| 动态标签 | 原生 LOS、Actor 复数场及路径记录。开发集另有基于连续有限面的支持证书。冻结 Test 的出生和消失指标按同一 UE–TX 链路上是否存在原生 Actor 记录计算 |

历史 100,025 参数 Neural Jones 只能修正已发现的有限面候选。其 36 个测试状态的候选在 2 mm 几何容差内覆盖 614/2,893 个原生 Actor 路径标识，学习并未带来实质 ΔH 或通信收益。其 128 动作 CPU 测试中机械和几何合计约 98.2%。本轮原生监督仍为原有 100K、种子 42、三阶镜面配置，已有高预算不收敛结论继续适用。报告中的 Full RT 是此冻结协议下的离线原生参考。

## 2. 参考方法与实现

Wang 等人的静态 FAS 工作使用稀疏 CSI 观测恢复一维连续孔径上的空间–频率场。Projected Helmholtz 模型保留未知激励项，散射可表示为连续角度–时延密度。UFNO 联合频谱截断、复数软阈值、局部分支和多尺度跳接。CST-NO 借用连续密度、SST 和导数监督，将输入改为已知三维环境与机械状态下的信道预测。这里未使用任何测试 CSI pilot 或无源 Helmholtz 残差。[论文原文 §§ II–IV](https://arxiv.org/html/2610.36787v1)

对查询坐标 \(p,R,t\)，用球面直达波作为物理基准。环境支路生成每个接收位置的共享低秩复数时延密度 \(\rho_{u,k}(\tau)\)。坐标支路读入真实 TX/RX 位置、两列局部朝向、相对车辆的方向和距离。它生成 \(b_{u,p,k}\) 及局部修正。动态支路使用当前车辆状态和严格更早一帧的位移、速度差与时间间隔，无 CSI 反馈。

\[
\widehat H_{up}(\nu) =
\frac{c}{4\pi f_c d_{up}}
e^{-j2\pi(f_c+\nu)d_{up}/c}
\left[
g_{\mathrm{LOS}} +
\sum_k b_{u,p,k}\int_0^{0.96\mu s}\rho_{u,k}(\tau)e^{-j2\pi\nu\tau}d\tau
+ \widehat q_{up}(\nu)
\right].
\]

- \(g_{\rm LOS}\) 由一次直线可见性和实际天线方向图、极化计算。静态 BVH 和 Actor 局部 BVH 只检查交点遮挡。网格摘要取 BS、RX 和中点附近三角面的距离、法向、材料。在线没有反射候选搜索、路径 ID 输入或 Sionna RT 求解。候选次数只用于独立消融。
- Coordinate 的环境支路为 DeepONet 风格 MLP，配同一坐标支路和连续读出。UFNO-style 与 CST 在规律的 **内部时延坐标**上做 32→16→32 点复数频谱混合、局部点映射和跳接。非规则三维坐标继续由坐标支路处理。对等宽密度单元解析积分包含 sinc 因子，输出带内任意频间点，单位载频相位只计一次。
- CST 的训练使用复数 CSI、Control/Action ΔH、固定朝向同面板阵元的定向空间差分、物理 Hz 频率差分、同轨迹同臂连续观测的时间差分和 Actor 链路存在标签。LOS 翻转、已知 Actor 支持变化和车辆附近无证书的链路分量被时间导数屏蔽。原生事件仍受全场和 ΔH 监督。
- 初次开发集诊断中，一些抽样子集的原生差分能量为零，使目标归一化病态。在第一次解码 Test 前加入按训练中位每项能量计算的分母下限。原开发诊断保存在 `cpu-normalization-diagnostic/`。正式独立评估使用原先 NMSE 定义，未改变评估分母标准。
- 训练只监督每面板元素 0、3 和 16 个覆盖原始频带的原生频点，每步固定规则抽取 12 个 RX。预注册 12 个单种子 CPU 试验，各七轮。Coordinate、UFNO-style 和 CST 分别为 96,281、96,485 和 98,269 参数。每个模型仅在粗分辨率 Validation 上选 epoch，指标为组中位 CSI NMSE 加 0.35 倍组中位 ΔH NMSE。主模型是配置预注册的 CST。留出测试不用于挑选消融版本。

## 3. EDoF 和模式

在 2.8 GHz 波长为 107.07 mm。按 75.71 mm 阵元对角线代入论文的一维带限参考，理想计数为 3。这个计数针对一条理论一维连续线，真实数据每面板只有两个训练采样点。联合面板的 32 训练端口样本二阶矩中，95% 能量秩为 **10**，参与率有效秩为 **3.99**。联合协方差的归一化特征谱和奇异值谱在 `test.json` 的 `EDoF` 字段，统计仅使用训练轨迹上的 16 个训练频点和对角端口。没有其它载频的重采集参考。

在同一已准备的 Validation 几何上，2 与 6 个潜时延 Fourier 模式的 3×40×64×64 模型读出 CPU 中位分别为 32.30 和 32.96 ms，各预热 6 次，计时 30 次。6 模式的独立 CSI NMSE 中位为 0.42049，相比 2 模式的 0.44147 较低，ΔH P95 从 1.07858 升到 1.10781。时延模式数和上述空间 EDoF 在代码中分开。

## 4. 独立测试和消融

同一冻结场景的 36 状态及 24 非 Control 动作。相位列为每状态物理参考非微弱项 P95 再取状态中位。Sum-rate 和 regret 单位为 bit/s/Hz。原生动作率按预测选中的动作回查 Full RT。实际波束率将预测 CSI 生成的 MRT 波束施加到原生信道。

| 方法 | CSI NMSE 中位 | ΔH NMSE 中位 | Phase P95 中位 rad | 原生 MRT regret 中位 | 实际波束 Sum-rate 中位 |
|---|---:|---:|---:|---:|---:|
| 冻结 Full RT oracle | 0 | 0 | 0 | 0 | 14.2770 |
| Static PNWO | 0.347597 | 1.009087 | 2.4179 | 0.00252 | 11.9416 |
| Physical Dynamic Visibility | 0.267666 | 1.008074 | 2.4575 | 0.01745 | 14.0921 |
| Dynamic Jones 无学习 | 0.249108 | 0.998431 | 2.4226 | 0.01745 | 14.3291 |
| Dynamic Neural Jones | 0.249091 | 0.998385 | 2.4218 | 0.01745 | 14.3205 |
| 历史同参数级 Direct Network | 1.011324 | 1.000000 | 2.9800 | 0.00103 | 0.1136 |
| 单直达物理 | 0.415632 | 0.996375 | 3.1255 | 0.04990 | 14.1166 |
| Coordinate | 0.420910 | 0.987485 | 2.6203 | 0.04990 | 1.5839 |
| UFNO-style | 0.450197 | 1.000663 | 2.7211 | 0.04990 | 1.3333 |
| CST-NO | 0.420487 | 0.989792 | 2.5063 | 0.04990 | 1.4452 |

历史方法复用同一冻结 test 轨迹的已有完整监督结果。CST 使用稀疏端口和频点监督，训练信息预算和历史方法不同。CST 的 CSI P95 为 0.79525，ΔH P95 为 1.10781，幅度 NMSE 中位为 0.22591，原生选中动作率中位为 14.13953，预测部署波束增益中位为 \(1.309\times10^{-7}\)（等功率线性量）。部署波束率显著下降，因此幅度、相位或动作排序的单项指标都不足以判定模型可替代物理解法。当前 CST 置信度在固定 0-logit 决策阈值下没有预测出正的 Actor 链路，出生和消失 F1 均为 0。Coordinate 为 0.0169/0.0564，已有动态 Jones 为 0.4331/0.4139。连续复场不输出原生 path ID，指标表示原生 Actor 链路的出现与消失。

| CST 消融 | CSI NMSE 中位 | ΔH NMSE 中位 |
|---|---:|---:|
| 完整模型 | 0.42049 | 0.98979 |
| 去全局 Fourier | 0.42954 | 0.99335 |
| 去局部修正 | 0.42151 | 0.98853 |
| 去时间输入 | 0.42490 | 0.99128 |
| 去 Sobolev | 0.46135 | 1.00693 |
| 去事件屏蔽 | 0.42026 | 0.98980 |
| 去 SST | 0.41874 | 0.98853 |
| 去场景网格输入和可见的直达物理项 | 0.83347 | 1.00121 |
| 加入历史离散 Actor 候选次数 | 0.42187 | 0.99412 |

单种子及两个独立测试轨迹不足以为小幅消融差异建立统计显著性。Sobolev 降低了当前 CSI 误差，SST 和事件掩码在本批数据上未检出独立增益。加入候选计数未改善结果。已知 Actor 的稳定链路时差 NMSE 中位仍约为 1.0001，不能据此认为网络学到了动态变化。

## 5. 跨分辨率和真实 OOD

| CST 查询 | CSI NMSE 中位 | ΔH NMSE 中位 |
|---|---:|---:|
| 32 训练类型阵元 × 16 训练类型频点 | 0.554658 | 0.969441 |
| 同 32 阵元 × 64 原生频点 | 0.554793 | 0.969392 |
| 64 实际阵元 × 64 原生频点 | 0.420487 | 0.989792 |
| 32 未监督的阵元 × 64 原生频点 | 0.366642 | 0.983368 |
| 同 64 阵元 × 95 同带宽频点 | 0.420503 | 0.989800 |

每组固定同一底层物理状态。95 点参考由该状态未去重的原生 CIR 在 −960 至 +930 kHz 直接求 Fourier 和，频带两端与 64 点原生 CSI 核验一致。离散网格上的重合预测点最大绝对差为 0。95 点及未监督阵元均未用于模型筛选。跨频率点数误差稳定。两组端口分布的信道难度不同，未监督端口的分数低不能解释为扩大孔径带来改善。

测试中 192 个不同 TX 位置距离训练集最近 TX 至少 71.80 m，包含地理站址差异。最低和最高测试车速为 3.19/9.10 m/s，超出训练的 4.36–6.82 m/s，12 个测试场景组均落在训练速度范围之外。因此位置、道路和速度的泛化评估是联合变化，无法把误差单独归因给一项。朝向的两列旋转表示与某个训练朝向完全相同，时序帧间隔为 0.05–0.90 s。额外的朝向、间隔内任意轨迹点、3D 孔径外插、其它载频或带宽及未知未来速度都没有原生配对参考。

可靠区分这些因素的下一轮最小开发方案为 6 个新站址或道路族，按 3/1/2 隔离。每族设两个预先冻结的速度档，每档采 6 个事件时间，每时间采 3 个合法位置与独立转动动作，共 216 个 Full64 状态。至少在留出站址独立采真正的新朝向与分数阵元位移；不同载频用同一物理状态做小规模配对原生复算，并重新核验材料响应与参考重复性。这个规模用于下一轮诊断，不构成统计充分性的承诺。本轮未生成这些数据。

## 6. 实际端到端性能

CPU Validation 路径使用原始机械动作策略与之前相同的两个 Actor 事件。机械推进经原控制器快照逐项交叉核验。128 个动作各有不同的合法 TX 位置，每 16 个一批，使用当前 Actor 可见性。场景和机械冷启动另计 39.67 秒。物理模型没有在线调用 Full RT，网络不接收历史候选计数。

| 阶段 | 单动作四次中位，s | 128 动作，s |
|---|---:|---:|
| 合法约束与机械推进 | 0.3780 | 53.2869 |
| 几何预处理及动态可见性 | 0.0112 | 3.9125 |
| 环境网络编码 | 0.0079 | 0.0458 |
| 坐标和局部算子 | 0.0026 | 0.2152 |
| 连续 CSI 解码 | 0.0099 | 1.1797 |
| 完整服务，含前缀、传输及读回 | 0.4457 | 59.0536 |

模型用准备好的张量生成信道的耗时约 0.010–0.025 秒级。完整动作延迟还包含原样机械约束和实际几何处理。该端到端结果为 2.17 动作/秒，历史 Neural Jones 为 1.96 动作/秒。几何阶段由历史 10.547 秒降至 3.913 秒。独立精度与真实波束率当前不支持等质量加速结论。

CUDA 探查记录位于 `runtime.log`。PyTorch 2.11.0+cu126 的设备数为 0，实际 kernel 创建返回 OS Error 304。沙箱没有 `/dev/nvidia*`，`nvidia-smi` 无法连接驱动。Dr.Jit 1.5.0 的 CUDA 后端初始化也失败，Mitsuba 3.9.1 无法激活 `cuda_ad_mono_polarized`，与 LLVM12 警告分开诊断。当前没有 L40 训练时间、模型峰值显存或 L40 推理结果。

## 7. 复现与产物

工作区新实验位于 `artifacts/neural_sim_v3/production-01/continuous-operator-v1/`。数据核验在 `audit.json`，CPU 固定权重、验证选择、逐状态评估、Pose 审计、完整时间和训练日志都在 `cpu-v1/`。训练和模型源码、开发包、冻结模型和测试包各有 SHA‑256。历史 corpus-504、dynamic-144 及其基线回执保持原有内容。

L40 命令如下。训练和留出测试分别绑定到 CUDA 实验的检查点。CPU 模型及历史测试包仍可独立读取。128 动作完整计时重复三次，各形状预热四次，计时同步 CUDA。

```bash
(
  set -euo pipefail
  cd /root/project/WiWo-MA
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

  sim=.venv-full/bin/python
  pt=.venv/bin/python
  root=artifacts/neural_sim_v3/production-01/continuous-operator-v1
  run="$root/l40-v1"
  held="$root/l40-data"

  "$sim" scripts/research/pnwo_cst_audit.py --out "$root"
  "$sim" scripts/research/pnwo_cst_data.py dev --out "$root"
  mkdir -p "$run" "$held/pack"
  if [ ! -e "$held/audit.json" ]; then cp "$root/audit.json" "$held/audit.json"; fi
  for split in train validation; do
    if [ ! -e "$held/pack/$split" ]; then
      ln -s "$(realpath "$root/pack/$split")" "$held/pack/$split"
    fi
  done

  log="$(mktemp "$run/gpu-XXXXXX.csv")"
  nvidia-smi -i 0 --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv --loop-ms=500 > "$log" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT

  if [ ! -f "$run/frozen.json" ]; then
    "$pt" scripts/research/pnwo_cst_fit.py fit --pack "$root/pack" --out "$run" --device cuda \
      2>&1 | tee -a "$run/fit.log"
  fi
  if [ ! -f "$run/validation.json" ]; then
    "$pt" scripts/research/pnwo_cst_fit.py validate --pack "$root/pack" --out "$run" --device cuda
  fi
  if [ ! -f "$run/test.json" ]; then
    "$sim" scripts/research/pnwo_cst_data.py test --out "$held" --frozen "$run/frozen.json"
    "$pt" scripts/research/pnwo_cst_eval.py --pack "$held/pack" --fit "$run" \
      --audit "$held/audit.json" --device cuda
  fi
  if [ ! -f "$run/mode-latency-cuda.json" ]; then
    "$pt" scripts/research/pnwo_cst_modes.py --pack "$root/pack" --fit "$run" --device cuda
  fi
  if [ ! -f "$run/live-cuda.json" ]; then
    "$pt" scripts/research/pnwo_cst_live.py --fit "$run" --device cuda --batch-repeats 3 \
      2>&1 | tee -a "$run/live.log"
  fi
)
```
