# DC-NWFS V3 · 车辆局部物理认证与连续环境加速

## 研究结论

采用真实车辆网格后，已见接收布局的姿态留出组 CSI NMSE 从 0.06546 降至 0.01615，部署 MRT 从 14.400 升至 15.717 bit/s/Hz。相同网格和模态表上的学习版本为 0.01621 和 15.646，未显示稳定的独立收益。两组未见 RX 区域的平均 CSI NMSE 为 0.36673，机械 ΔH P95 为 0.96137。当前后端可用于 Full64 闭环接口开发和压力测试，尚未通过 World Action Model 正式训练准入。

四张 L40 完成 128 个新 Full64 定向状态。端点打包优化后，10,000 步正常车速压力测试耗时 154.27 s，连续单步中位 14.61 ms，在线 RT 调用 0 次。新增车体几何检查提高了可信度，也使 V3 GPU 单状态完整 CSI 读出耗时超过 1–5 ms 目标。

## 冻结协议和实测数据成本

沿用 16 面板、每面板 4 端口、40 单端口 UE、64 个子载波、2.8 GHz 和 30 kHz 间隔。TX 为 tr38901 垂直极化，RX 为 iso 垂直极化。工程标签使用 100K 射线/源、seed 42，启用 LOS 和最高三阶镜面反射，关闭漫反射、折射和绕射。每组包含 Control、亚波长平移、旋转及多面板联合动作。每个机械终态分别在有车及无车条件下求解，两次使用相同端口位置、朝向、时间和链路配置。

| 数据 | 完整事件组 | Full64 状态 | 用途 |
|---|---:|---:|---|
| 历史 V2 训练 | 10 | 80 | 增量学习基准 |
| V3 训练新增 | 12 | 96 | 遮挡、恢复与新生反射定向采样 |
| V3 姿态开发留出 | 2 | 16 | 同场景已建表，动作姿态留出 |
| V3 RX 区域开发留出 | 2 | 16 | 同场景已建表，接收区域留出 |
| 200K 预算复核 | 2 | 8 次额外求解 | 有车条件下复求全部动作 |
| 冻结后新车辆路线 | 1 条 | 10 个时间采样 | 正常车速、遮挡附近加密回核 |
| 冻结后闭环策略 | 2 次决策 | 8 个动作终态 | 先执行模型选择，再原生回核 |

开发事件采自四个已有站点的车辆轨迹，重新冻结端点、机械动作和事件时刻。训练和开发留出按完整事件隔离。新路线按车辆网格与几何见证线段筛选。旧有两条封存路线未使用。开发组数量和独立路线数量分别统计。

四路采集进程耗时 607.0、724.3、740.7 和 752.3 s，合计 0.784 GPU·h。每状态含导出的中位耗时 16.37 s，P95 为 19.32 s。各进程场景初始化 162.0–163.9 s，最高 Dr.Jit watermark 5.54 GB。128 个状态原始归档 199.1 MB。增量数据编译和独立 Actor 认证共 148.0 s，产物 105.3 MB。存档的最大 CIR→CFR NMSE 为 5.23×10⁻¹⁴。原始 CSI、CIR、逐源记录及 SHA‑256 均保留。 [冻结计划](../../artifacts/neural_wireless_environment_v3/plan.json) · [数据清单](../../artifacts/neural_wireless_environment_v3/dataset/manifest.json)

## 模态物理读出和动态认证

训练事件在离线阶段构建静态及 Actor 局部表面链。FP64 更新几何镜像、驻点、传播长度、方向图、极化与 Jones 级联。载频和子载波使用解析相位。按模态调制可见性，再在 Full64 频点相干叠加。

车辆局部 BVH 有 15,803 个三角面和 4,095 个节点。GPU Triton 对冻结模态的传播段执行 FP64 开线段求交，端点阈值 20 µm。沿 Actor 反射点法线 ±0.12 mm 检查真实表面，再检查各段有无穿过车体。在线物理门限定于 Actor 局部几何。静态有限面和全场景可见性的完整独立核验用于两组离线参考。6,144 个独立 CPU/GPU 射线回归无差异。四个开发组在启用的静态和 Actor 模态上无掩码差异。未用静态或填充槽位上的中间诊断差异保留在逐组结果。

设冻结核为 \(K_m(f;s)\)，闭式中心系数为 \(a_m\)。静态模态为 \(K_m a_m v_m\)，车辆模态为 \(K_m (a_m+\delta a_m) q_m\)。2,964 参数共享网络以真实网格遮挡为先验估计可见性 \(v_m\)，输出有界复散射偏差 \(\delta a_m\)。\(q_m\) 由局部表面和逐段无遮挡共同决定。高阶消融另有可学习置信度。训练组合完整复数 CSI、组内机械 ΔH、有车减无车相干差分、Actor 弱链路能量约束和软可见性监督。动作损失能量分母下限为 5×10⁻⁷，评价保留所有动作。病态逆系数未用作监督标签。 [模型源码](../../scripts/research/dcn3_fit.py) · [网格回归](../../artifacts/neural_wireless_environment_v3/actor-ray-parity.json)

## 动态误差 Oracle

四个历史 V2 开发事件使用冻结权重。A 为 V2 学习可见性加一阶 Actor。B 仅以 CPU 车体网格掩码替换静态可见性。C 保留预测静态可见性，加入目标原生 Actor 总复场。D 使用 CPU 局部静态掩码及原生一阶 Actor 复场。E 在 A 上增加通过局部认证的冻结高阶模态及预测系数。F 使用 CPU 局部静态掩码及原生 Actor 总复场。B、D、F 保留已冻结静态模态表。C、D、F 使用目标原生真值，属于离线诊断。

| 旧开发组 | A CSI / ΔH P95 | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| pair-10 | .0555 / .3010 | .0174 / .2994 | .0553 / .3006 | .0171 / .2992 | .0555 / .3011 | .0164 / .2989 |
| pair-11 | .0423 / .0555 | .0353 / .0553 | .0103 / .0554 | .0039 / .0552 | .0424 / .0555 | .0039 / .0552 |
| pair-12 | .0482 / .3980 | .0320 / .3882 | .0461 / .3983 | .0308 / .3885 | .0480 / .3980 | .0298 / .3885 |
| pair-13 | .0449 / .2990 | .0372 / .2989 | .0234 / .2935 | .0213 / .2989 | .0408 / .2943 | .0155 / .2934 |

pair‑10 部署 MRT 从 A 的 20.72 升至 B 的 23.23。pair‑11 主要受益于目标 Actor 复场。pair‑13 的 F 虽然 CSI 大幅改善，部署 MRT 仍由 14.74 降至 14.55。即使提供真实 Actor 复场，机械 ΔH P95 仍可高达 0.3885。四组包围盒误遮累计 17,762 个静态模态实例，漏遮 0 个。V3 四组开发事件另有 8,343 个误遮与 0 个漏遮。计数来自相同候选表逐段对照，表外传播未计入。 [A–F 原始结果](../../artifacts/neural_wireless_environment_v3/dynamic-oracle.json)

## 配对学习、传播支持和通信性能

均用有车原生标签。CSI 为逐组全局 NMSE 的等权平均。通信速率是在原生 CSI 上部署预测 MRT 波束的平均值。姿态留出原生 MRT 为 16.447，RX 留出为 12.868 bit/s/Hz。各方法使用相同数据划分和功率协议。

| 方法 | 姿态 CSI | 姿态 ΔH 中位 / P95 | 姿态部署速率 | RX CSI | RX ΔH 中位 / P95 | RX 部署速率 |
|---|---:|---:|---:|---:|---:|---:|
| 闭式 + 车辆包围盒 | .06546 | .20086 / .68549 | 14.400 | .46619 | .91601 / 2.01444 | 8.703 |
| 端点局部插值 + 包围盒 | .06734 | .20439 / .72843 | 13.811 | .47929 | .92428 / 2.07948 | 8.646 |
| V2 可见性 + 一阶重训 | .05009 | .18723 / .60646 | 14.548 | .39151 | .89388 / .95398 | 9.593 |
| 闭式 + 真实车体网格 | .01615 | .15430 / .44025 | 15.717 | .36674 | .80560 / .96135 | 9.370 |
| V3 认证可见性 + 一阶 | .01621 | .15288 / .43992 | 15.646 | .36673 | .79509 / .96137 | 9.423 |
| V3 认证可见性 + 高阶 | .01621 | .15275 / .43992 | 15.668 | .36701 | .79536 / .96140 | 9.420 |

V3 姿态和 RX 的组级 Phase P95 均值分别为 46.39° 和 122.60°。动作收益 Spearman 为 0.60 和 0.10，Kendall 为 0.50 和 0.17，最优动作平均 regret 为 0.133 和 0.242 bit/s/Hz。波束部署损失为 4.87% 和 26.77%。RX 组用 V2 重训后的 ΔH P95 略低，包围盒确定性方法在同一 RX 组的 Spearman 为 0.80。通信决策和绝对 CSI 给出了不同排序。

姿态与 RX 的绝对机械差分误差能量中位分别为 1.40×10⁻⁵ 和 2.58×10⁻⁵。12 个动作都高于训练归一化下限。在 RX 留出的 3 个真实差分能量至少为 10⁻⁵ 的动作中，差分 NMSE 中位仍有 0.91993，绝对误差能量中位为 5.06×10⁻⁴。尾部失败同时出现在高差分能量动作。

7,136 个 Actor 模态实例仅 88 个通过局部门。强认证压低虚假弱链路，同时暴露了一阶新生场的表示缺口。V2 重训在四组中输出 358 个虚假 Actor 链路。V3 一阶输出 0 个，按原生记录计的 Actor 能量召回也为 0。高阶只在两个组恢复约 0.94% 和 1.84% 的 Actor 能量，并出现 4 个虚假链路。其 CSI、ΔH 和部署通信性能与一阶相近。冻结在线回核使用一阶模型。 [逐组相干场、弱链路及动作统计](../../artifacts/neural_wireless_environment_v3/model-learn/evaluation.json)

### 学习曲线和新布局

| 训练状态 / 事件组 | 共同姿态组 CSI | 共同姿态组 ΔH P95 | 两个 RX 留出 CSI | RX ΔH P95 | RX 部署速率 |
|---|---:|---:|---:|---:|---:|
| 80 / 10 | .01418 | .48720 | .36834 | .96428 | 9.909 |
| 128 / 16 | .01381 | .48680 | .36684 | .96450 | 9.937 |
| 176 / 22 | .01318 | .48658 | .36673 | .96137 | 9.423 |

最小档缺少一个站点的训练覆盖，姿态曲线在共同的 cert‑12 上计算。扩大后姿态 CSI 下降，ΔH 尾部几乎无变化，RX 通信也未随数据单调改善。三档冻结拟合分别耗时 9.93、14.03 和 20.80 s。嵌套实验同时改变训练样本与从训练子集编译的模态表。当前结果不足以支持照搬协议扩到 512 个状态。

cert‑13 的新布局适配中，未预建表时用真实网格 LOS，CSI 0.31134、ΔH P95 0.90359、部署速率 4.214。1 个校准组 8 个状态时为 0.02145、0.16210、9.382。3 个校准组 24 个状态时为 0.01924、0.16831、9.155。原生 MRT 为 9.351。按本轮中位求解时间折算，1 组和 3 组分别需要约 131 s 和 393 s 热态求解，另有场景冷启动。适配实验复用实际已采集组。 [布局适配](../../artifacts/neural_wireless_environment_v3/layout-adaptation.json)

冻结核逐状态信息上限使用目标 CFR 拟合，保留相同相位基元和 Actor 局部门，并允许重新拟合所有静态分量。cert‑12、14、15 的 CSI 分别由 .01318、.01661、.71720 降至 9.48×10⁻⁷、2.24×10⁻⁴、4.04×10⁻⁶。加入高阶几乎未改善上限。窄带同链路模态可高度相干，这一结果提示先诊断 cert‑15 的链路支持和系数泛化。目标场投影无法证明在线可辨识性或完整路由覆盖。 [冻结核诊断](../../artifacts/neural_wireless_environment_v3/post-freeze-diagnostics.json)

## 100K、200K 与跨动作认证参考

在 cert‑12 和 cert‑14 上以 seed 42 复求同一有车终态。两个预算的四臂有序传播表面链取并集，在各动作分别用相同候选集完成连续有限面求解、驻点、完整静态与 Actor 可见性、传播距离和 Jones 认证。独立复场按链路、驻点和材料区分认证轨迹。几何上等价的独立认证重复轨迹只计一个，原生两组 CIR 和多重性全部保留。仍有未认证和表外模式，因此认证并集本身不是完整信道真值。

| 组 | 并集候选 / 每动作未决 | 200K 对 100K 的机械 ΔH NMSE | 认证并集对 100K 的机械 ΔH NMSE | 最佳动作 100K / 200K / 认证 |
|---|---:|---|---|---|
| cert‑12 恢复 | 12,246 / 173–188 | .375 / .746 / .103 | .123 / .554 / .052 | 旋转 / 微平移 / 微平移 |
| cert‑14 遮挡边缘 | 1,973 / 91–96 | 4.469 / .461 / 1.308 | .253 / .708 / .693 | 微平移 / 微平移 / 微平移 |

三列机械 ΔH 对应微平移、旋转、联合动作。cert‑12 的 100K 与 200K 动作 Spearman 0.40、Kendall 0.33。100K 微平移落后旋转 0.236 bit/s/Hz，二者相对 Control 的跨预算经验差异合计 0.818。cert‑14 三套参考排序一致，但第一与第二名只差 0.0807，跨预算变化范围大于此差值。应保留原始排名、并列判定和参考间差异。经验差异仅用于诊断争议动作。

cert‑12 的 V3 相对 100K 动作误差为 .094/.530/.035，换用认证并集为 .028/.042/.021。cert‑14 则由 .689/.471/.584 变为 1.257/2.500/.856。参考变化的影响既可能放大、也可能缩小代理误差。跨预算额外求解耗时 0.104 GPU·h，跨动作有限面认证与评估共 50.88 s。现有结果支持把固定 100K、独立认证及未决路径分开记录。 [有限面并集与原生对照](../../artifacts/neural_wireless_environment_v3/reference-audit.json) · [动作争议审计](../../artifacts/neural_wireless_environment_v3/decision-audit.json)

## 计算优化与端到端计时

沿用已有精准机械积分、方向/碰撞限制、动作预检和同初始状态批处理。连续步仅在所有控制器静止且未来无待调度命令时使用一次静默检查，其余走原积分路径。缓存端口打包中逐字节相同的面板位姿。车辆和用户仍根据当前时间推进，分支终态按实际位置及旋转打包。GPU 常驻静态模态、Actor BVH、模型和推理图，完整 CSI 先生成于 GPU，再在 GPU 构建部分 Observation 和计算 MRT reward。CPU 与 GPU 通过紧凑二进制端点传输。

原 V2 冻结模型的同输入回归覆盖 100 个机械快照，机械状态、完整 CSI、Observation 和 Reward 最大差均为 0。端点缓存优化的 300 步回归覆盖空闲、运动和调度混合，各步控制器快照和端口包逐字节相同，16 步进入静默快路径，其余使用原积分器。15 次 V3 完整场切片与 Observation 一致。成对测量机械推进加打包中位 4.88 ms 降至 3.09 ms。CPU/GPU 车辆射线结果和碰撞回滚均有单独回归。GPU 计算中的 FP64 几何未改用低精度。 [旧模型等价性](../../artifacts/neural_wireless_environment_v3/timing-equivalence-v2.json) · [新机械打包等价性](../../artifacts/neural_wireless_environment_v3/endpoint-equivalence.json)

单个 Full64 完整 CSI 的热态 CUDA 图中位 6.16 ms，GPU 子进程含完整 CSI 回传为 6.87 ms，主进程端到端取回为 8.48 ms。H2D 中位 0.064 ms。输出同步等待及回传约 6.37 ms，与 GPU 图已覆盖的工作时间重叠。多批计时峰值显存 allocated 442 MB、reserved 1.185 GB，父进程 RSS 约 144 MiB。独立同步的 eager 阶段诊断记录在 post-freeze 产物，单状态几何、网格及系数合成中位分别为 12.37、2.99、1.42 ms。eager 计时和热态 CUDA 图计时属于不同协议。

| 批量 | 独立环境 10 ms 步总耗时，中位 / P95 / P99 ms | 环境步/s | 同初态 0.4 s 分支总耗时，中位 / P95 / P99 ms | 分支/s |
|---:|---:|---:|---:|---:|
| 1 | 13.66 / 14.20 / 14.21 | 73.2 | 63.69 / 64.14 / 64.18 | 15.7 |
| 8 | 30.99 / 33.32 / 33.37 | 258.2 | 158.28 / 159.42 / 159.52 | 50.5 |
| 32 | 98.10 / 99.18 / 99.21 | 326.2 | 558.14 / 591.42 / 594.38 | 57.3 |
| 128 | 353.93 / 363.85 / 364.15 | 361.7 | 2137.39 / 2139.70 / 2139.91 | 59.9 |
| 256 | 856.40 / 1845.01 / 2478.00 | 298.9 | 4288.11 / 4295.18 / 4295.81 | 59.7 |

独立环境批量测量每档 10 个热样本，反事实每档 3 个热样本，尾部百分位为样本统计。0.4 s 的 128 分支中位机械加打包 1.788 s，GPU 图含通信 reward 0.346 s。256 环境并行在 CPU 端存在明显尾延迟。GPU 常驻并未消除 CPU 积分成本。两种时钟均完整生成 Full64 CSI，并在线生成 Observation 和 Reward。 [完整计时](../../artifacts/neural_wireless_environment_v3/timing-v3-packed.json)

独立的 1,000 步遥测轮次在热态采到 23 个约半秒窗口。进程树 CPU 使用中位约 1.01 个核心，L40 设备利用率中位 32%，实测采样最高显存 827 MiB。该轮以系统采样观察利用率，不能替代 CUDA allocator 峰值。 [原始系统采样](../../artifacts/neural_wireless_environment_v3/stress-1000-telemetry.json)

## 正常车速与闭环可信性

车辆使用原始时间戳，速度倍率 1.0。端点打包优化后的 1,000 步耗时 15.63 s，是一个无重置片段。10,000 步耗时 154.27 s，吞吐 64.82 步/s，中位 14.61 ms，P95 17.05 ms，P99 53.71 ms。其机械推进和打包中位 8.26 ms，GPU 图中位 4.80 ms，初次初始化与预热 3.83 s。早期同轨迹协议轮次为 178.54 s，中位 15.99 ms。长跑在两条原始路线之间交替，物理推进共 100 s，包含 11 个片段、10 次 episode reset。动作在线生成，所有步骤生成完整场，定期回传完整场并检查有限性和 Observation 等价性。原生 RT 调用始终为 0。该测试验证运行稳定性。物理精度来自下述独立原生采样。 [1,000 步](../../artifacts/neural_wireless_environment_v3/stress-1000-normal-packed.json) · [10,000 步](../../artifacts/neural_wireless_environment_v3/stress-10000-normal-packed.json)

新完整路线长度约 5.9 s，使用模型冻结后原生采集的 10 个物理点核验。Actor 网格见证链路与原生 LOS 在 10 个点全部一致，3.32 s 和 3.48 s 遮挡，3.54 s 已恢复。V3 CSI NMSE 均值 .01481、中位 .01393、P95 .02774，逐状态 Phase P95 的中位数 62.00°。相邻不等间隔采样的机械和车辆综合 ΔH 中位 .14619，P95 .50454，复归一化相邻相关相位误差 P95 0.525°。部署 MRT 23.429，原生自用 24.688，损失 5.10%。同输入的冻结网格闭式、V2 重训和高阶的部署速率分别为 23.448、22.177 和 23.412。新路线仍位于已建表站点。由于只有十个稀疏物理采样点，不能推定每一机械步均与 RT 相符。 [独立路线](../../artifacts/neural_wireless_environment_v3/holdout/trajectory/result.json) · [独立 LOS 见证](../../artifacts/neural_wireless_environment_v3/holdout/trajectory/witness-visibility.json) · [已冻结模型同轨迹对比](../../artifacts/neural_wireless_environment_v3/holdout/paired-models.json)

两次 0.4 s 贪心决策共四个动作/决策。策略先冻结所选动作、其余候选终态和预测，随后验证八个终态。第二个控制态继承第一次的实际机械选择。两轮的动作选择 regret 分别为 0.0961 和 0.0098 bit/s/Hz，所选动作的同动作波束 regret 为 0.2927 和 1.3985。预测环境速率比实际部署高 0.3261 和 1.8319。对近似相同的通信速率使用中间并列秩后，Spearman 为 0.80 和 0.33，Kendall τ-b 为 0.67 和 0.20。第二轮显示策略仍可能高估真实部署收益。没有据此重训或改变冻结模型。 [闭环原始回执](../../artifacts/neural_wireless_environment_v3/holdout/policy/result.json) · [并列动作重算](../../artifacts/neural_wireless_environment_v3/decision-audit.json)

## 准入判断

无在线 RT、无当前目标 CSI/CIR、完整 Full64 CSI、合法连续机械动作、正常车速稳定运行均已验证。相对研究门槛，姿态 CSI 约为上限的 1.6 倍，RX 约 36.7 倍。机械 ΔH P95 约为上限的 4.4 和 9.6 倍。独立路线部署损失略高于 5%，动作相关性未稳定接近 0.95。最终单步中位仍高于 10 ms，新增认证后的完整 GPU 读出仍高于 5 ms。

优先保留实际有效的静态模态级车体可见性。在训练域内进一步补齐车辆一阶合法表面支持和相干复场标签，以配对运动复核短时变化。微动作重点验证参考间不能解释的可复现变化。应以候选覆盖、低能量链路、部署通信和 ΔH 尾部共同判断扩大采集的价值。当前证据不足以直接扩大到 512 或 2,048 状态。尚未开展正式 World Action Model 训练和 100,000 步压力测试。

## 复现与验证

7 个机械与回滚测试、2 个张量数学测试通过。四卡归档、原始路径、模型和闭环提交哈希见 [机器可读总回执](../../artifacts/neural_wireless_environment_v3/final-study-receipt.json)。本轮共 154 次正式原生求解，其中 146 个不同物理状态，另外 8 次为预算复求。

在项目根目录执行。使用新输出目录复现采集，冻结后再获取新路线的原生标签。原生收集按 lane 提交，允许同一目录针对失败 lane 续跑。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
D="$PWD/artifacts/neural_wireless_environment_v3-replay"
N="$PWD/.venv-full/bin/python"
T="/root/anaconda3/envs/pointnet_gpu/bin/python"
export TRITON_CACHE_DIR="$D/cache/triton"
"$N" scripts/research/dcn3_capture.py freeze --out "$D"
"$N" scripts/research/dcn3_capture.py holdout --out "$D"
for lane in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$lane "$N" scripts/research/dcn3_capture.py capture --out "$D" --lane "$lane" > "$D/lane-$lane.log" 2>&1 &
done
wait
"$N" scripts/research/dcn3_bvh_build.py --out "$D/actor-bvh.npz"
"$N" scripts/research/dcn3_cert.py --out "$D"
CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_mesh.py --out "$D"
"$N" scripts/research/dcn3_dataset.py --out "$D" --bins 8
"$N" scripts/research/dcn3_oracle_inputs.py --out "$D"
CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_oracle.py --out "$D"
for kind in box local v2 mesh learn high; do
  CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_fit.py fit --kind "$kind" --count 22 --data "$D/dataset" --out "$D/model-$kind"
  CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_fit.py eval --data "$D/dataset" --mesh "$D/actor-bvh.npz" --out "$D/model-$kind"
done
for count in 10 16; do
  CUDA_VISIBLE_DEVICES=1 "$T" scripts/research/dcn3_fit.py fit --kind learn --count "$count" --data "$D/dataset" --out "$D/model-learn-$count"
  CUDA_VISIBLE_DEVICES=1 "$T" scripts/research/dcn3_fit.py eval --data "$D/dataset" --mesh "$D/actor-bvh.npz" --out "$D/model-learn-$count"
done
CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_adapt.py --out "$D"
CUDA_VISIBLE_DEVICES=0 "$T" scripts/research/dcn3_diagnostics.py --out "$D"
CUDA_VISIBLE_DEVICES=0 "$N" scripts/research/dcn3_reference.py capture --group cert-12 --out "$D"
CUDA_VISIBLE_DEVICES=1 "$N" scripts/research/dcn3_reference.py capture --group cert-14 --out "$D"
CUDA_VISIBLE_DEVICES=0 "$N" scripts/research/dcn3_reference.py evaluate --out "$D"
CUDA_VISIBLE_DEVICES=0 "$N" scripts/research/dcn3_holdout.py trajectory --out "$D"
CUDA_VISIBLE_DEVICES=2 "$N" scripts/research/dcn3_holdout.py policy --out "$D"
CUDA_VISIBLE_DEVICES=2 "$N" scripts/research/dcn3_holdout.py compare --out "$D"
"$N" scripts/research/dcn3_decisions.py --out "$D"
"$N" scripts/research/dcn3_decisions.py --out "$D" --witness
CUDA_VISIBLE_DEVICES=1 "$N" scripts/research/dcn3_bench.py verify-clock --out "$D" --result "$D/endpoint-equivalence.json"
CUDA_VISIBLE_DEVICES=1 "$N" scripts/research/dcn3_bench.py multi --out "$D" --result "$D/timing-v3-packed.json"
CUDA_VISIBLE_DEVICES=1 "$N" scripts/research/dcn3_bench.py stress --count 1000 --out "$D" --result "$D/stress-1000-normal-packed.json"
CUDA_VISIBLE_DEVICES=1 "$N" scripts/research/dcn3_bench.py stress --count 10000 --out "$D" --result "$D/stress-10000-normal-packed.json"
"$N" scripts/research/dcn3_summary.py --out "$D"
"$N" -m pytest -q tests/neural_wireless_environment_v2/test_mechanics.py tests/neural_wireless_environment_v3
"$T" -m unittest discover -s tests/neural_wireless_environment_v2 -p test_device_math.py
~~~
