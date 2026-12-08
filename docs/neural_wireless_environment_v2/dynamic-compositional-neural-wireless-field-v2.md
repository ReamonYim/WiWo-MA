# DC-NWFS V2：连续复系数、动态配对场与环境执行

## 1. 结论

在 16 面板、64 TX、40 UE、64 子载波的 Full64 配置完成 **128 个新增工程参考状态**，训练和评价了六种同在线信息条件的方法，以及 32、56、80 个训练状态的嵌套对照。新增的有车/无车配对确立了动态静态调制的学习收益。车辆恢复验证的动态 CSI NMSE 从闭式法的 **0.09466 降至 0.05318**，未见 RX 区域从 **0.09585 降至 0.04763**。相同两组的车辆配对差分也改善。机械 ΔH 尾部仍显著高于 0.1。混合高阶车辆模态提高 Actor 能量覆盖，但独立精度收益未成立。 [研究回执和各划分结果](../../artifacts/neural_wireless_environment_v2/study-receipt.json)

V2 单状态完整 CSI 的 L40 热态中位 **2.38 ms**。1、8、32、128、256 个合法反事实分支的完整环境测量如下。128 分支复测中位 **1.98 s**，机械与端点打包约 **1.78 s**。完整单分支仍为 **62.84 ms**，对应 0.4 s 的机械仿真时域。**当前不满足 Wireless World Action Model 训练准入。** [V2 完整环境复测](../../artifacts/neural_wireless_environment_v2/benchmark-v2-recheck.json)

## 2. V1 Oracle 的信息边界与复系数可辨识性

V1 的「匹配原生复场」Oracle 用训练侧冻结的平面链表匹配目标 RT 原始记录。它没有给冻结表增加新的传播基元，但使用了目标态的离散路径身份、复系数、传播记录多重性和原生时延。其第一支直接在原生时延上合成匹配记录。第二支用冻结平面从目标端口重新计算像点距离，再用目标原生系数重新移相。两支均绕开正式前向的 Jones 增益、可见性和单个复系数参数化约束。因此 V1 数字衡量的是匹配支持和几何距离，而非仅替换系数的同前向 Oracle。使用完整原生路径的 CIR→CFR 重建另给出机器精度的原生记录闭合检查。 [V1 匹配算法](../../scripts/research/dcn_oracle.py) · [原始 V1 Oracle](../../artifacts/neural_wireless_environment_v1/static-span-oracle.json)

本轮增加严格的冻结物理前向诊断。对每个 UE–TX 链路保护完整冻结核矩阵 \(A\in\mathbb C^{64\times M}\)，列包含相同的物理增益、相位和固定支持。以闭式系数 \(c_0\) 为中心，仅拟合目标 CFR \(y\) 的可观测子空间：
\[
\widehat y = A c_0 + U_r U_r^H (y-A c_0).
\]
原始列用于场重建，归一化列用于奇异谱诊断，相对截断 \(10^{-3}\)，另检查 \(10^{-6}\)。验证不使用目标路径、目标材质、目标几何或新增基元，特权输入仅为完整目标复数 CFR。这是离线信息上限。 [严格冻结 Oracle 源码](../../scripts/research/dcn2_oracle.py) · [完整条件数、相干交叉项与上限](../../artifacts/neural_wireless_environment_v2/strict-span.json)

| V1 Full64 静态组 | 在线神经 CSI NMSE | 严格冻结核 Oracle CSI | 严格 Oracle ΔH 中位 |
|---|---:|---:|---:|
| 固定 RX 未见姿态 | .003953 | \(7.08\times10^{-8}\) | \(1.29\times10^{-7}\) |
| 未见 RX 区一 | .054593 | \(1.15\times10^{-7}\) | \(1.20\times10^{-6}\) |
| 未见 RX 区二 | .013824 | \(4.54\times10^{-7}\) | \(1.48\times10^{-6}\) |

固定 RX 总误差 .003953，大部分为可观测投影内的系数预测差 .0039533，投影外约 \(7.1\times10^{-8}\)，相干交叉项约 \(-8.3\times10^{-12}\)。约 **98.7%** 的多模态链路在该截断下相对秩不足。有效秩占比中位 **.556**，LOS 与其他列的归一化相关中位 **.977**。带零奇异值的条件数受 \(10^{-18}\) 的数值下限约束，记录的中位超过 \(2.0\times10^{18}\)。这解释了严格 Oracle 甚至可以低于原生身份匹配 Oracle：相近的物理核可以相干拟合没有匹配到的能量，仍无法恢复唯一的传播身份或复系数。该结论针对 1.92 MHz 窄带、单极化 Full64 和此试验支持，不外推至更宽带或新城市。

对新增训练集持续存在的无车模态，去载频前→去载频后的组内相位 P95 中位分别为 **11.07°→.0116°**（平移）、**1.054°→.0085°**（旋转）、**44.23°→.0172°**（联合）。再用姿态及 Jones 增益输运 Control，持续模态的相对复系数不匹配中位为 \(4.73\times10^{-7}\)、\(1.56\times10^{-8}\)、\(2.50\times10^{-6}\)。统计仅对两个端点都非弱且有可用极化增益的模式，出生/消失另计。这说明稳定传播的解析相位和方向图已经解释大量运动变化。耦合系数监督应通过最终相干场和独立认证信息约束，而非强制一个病态逆解。 [持续模态及出生/消失明细](../../artifacts/neural_wireless_environment_v2/modal-smoothness.json)

## 3. 定向采集与隔离

| 划分 | 物理事件组 | Full64 状态 | 作用 |
|---|---:|---:|---|
| Train | 10 | 80 | 来自三个已开放场景布局。离线模态表和参数 |
| Pose / event | 2 | 16 | 已有场景布局，留出车辆恢复及合法机械动作组 |
| RX region | 2 | 16 | 未见 RX 平移区域的深遮和退出边界 |
| Route plus layout | 2 | 16 | 冻结模型后以无表物理 LOS 规则评价的新路线和 BS/UE 布局 |
| 200K 重算 | 2 组的有车臂 | 8 | 原轨迹、端点和 seed 不变，只作不确定性复核 |
| 独立轨迹稀疏长段 | 1 条，8 个地面真值时刻 | 8 | 新 car3 车辆轨迹，使用已训练 BS/UE 布局，权重冻结后采集 |

主计划每组四个控制动作臂，各有无车/有车两个状态，合计 **64 独立端点配对，128 完整状态**。臂为 Control、\(\lambda/32=3.35\) mm 平移、±0.65° 旋转与 \(\lambda/8=13.38\) mm 加旋转的四面板联合动作。采集覆盖进入前、深遮、反射新生、退出前、恢复。配对双方 TX/RX 坐标、朝向、时间、材料档案及其他 RT 配置核验一致。车体使用既有六部件标称材料，保留单独材料来源哈希。采集包含原始 CSI、所有 CIR 记录及端口，全 CFR 重建最大 NMSE **5.23×10⁻¹⁴**。 [冻结计划](../../artifacts/neural_wireless_environment_v2/plan.json) · [配对清单](../../artifacts/neural_wireless_environment_v2/dataset/manifest.json) · [材料参数](../../artifacts/neural_wireless_environment_v2/materials.json)

四 L40 原生 Sionna RT 2.2.0，2.8 GHz，64×30 kHz，真实 64 发射与 40 接收端口，最多三阶镜面，固定 100K 射线/源、seed 42、每块 4 端口。主计划每状态中位 **15.36 s**、P95 **22.74 s**，四 lane 进程聚合 **.778 GPU·h**、最慢 lane **733.5 s**，原始磁盘 **221.0 MB**，最大 allocator watermark **5.68 GB**。8 次 200K 对照另用 **.105 GPU·h**。独立长段的八次额外标签约 **152.7 s**。总计 **144 次原生求解，136 个不同物理状态**。V1 的历史数据用来对照和验证范围，没有重复求解。历史 V3 两条封存路线不在本轮训练或评估计划中。新布局的 LOS 外推无学习模态，另列为失败边界。 [原生统计及档案哈希](../../artifacts/neural_wireless_environment_v2/study-receipt.json) · [独立路线冻结记录](../../artifacts/neural_wireless_environment_v2/long-plan.json)

## 4. 系数场与动态组合

保留 V1 解析载频和频率相位、镜面像点距离、材料、极化及矢量 Jones。每场景用训练有车与无车档案编译 UE/面板模态表，为 actor-local 平面与混合链保留直接读出。网络读取站位、入射几何、实际姿态、材料、局部平面坐标和可见性间隙。闭式系数由训练数据正则化估计，静态系数通过相对幅相有界参数化。动态使用车体坐标和按段计算的有向箱交点先验及连续近边距离特征。可见性门控在未相干积累的模式上计算。
\[
\widehat H = \sum_{m\in S}\Psi_m c_m V_m+
             \sum_{m\in A}\Psi_m a_m+
             \sum_{m\in M}\Psi_m b_m.
\]
其中 \(S,A,M\) 分别为静态、Actor 一阶和含 Actor 的多阶模态。无车时 \(V=1\) 且两类动态项为零。三类共用物理核 \(\Psi\)，有车/无车的静态系数输入独立于 Actor。训练同时优化绝对 CSI、同组机械 ΔH、有车减无车的差分和相干 Actor 总场，保留弱链路罚项及归一化能量下限。中间训练中未把辅助手段产生的逆系数向量作为监督。动态表的准确性仍受训练覆盖、有限反射面近似、包围盒误杀与未枚举模态限制。 [V2 连续场实现及公平对照](../../scripts/research/dcn2_fit.py)

## 5. Full64 结果

下表 CSI 为分组全局 NMSE 的等权宏平均，ΔH 中位/P95 用全部机械臂，部署 Sum-rate 在同一原生真值上计算。所有方法的输入均为真实当前物理态和离线资产，从未使用当前原生 CSI、CIR 或目标传播支持。

| 有车方法 | 恢复 CSI | 恢复 ΔH 中位 / P95 | 恢复部署率 | 未见 RX CSI | 未见 RX ΔH 中位 / P95 | 未见 RX 部署率 |
|---|---:|---:|---:|---:|---:|---:|
| 直接 CSI | .85670 | .880/.946 | 4.030 | 1.40874 | 1.026/1.114 | 3.030 |
| 静态场 + 动态回归 | .06024 | .0558/.297 | 11.398 | .45218 | .1208/.430 | 9.582 |
| 闭式 + 物理盒遮挡 | .09466 | .0523/.288 | 16.308 | .09585 | .1051/.401 | 16.215 |
| 局部连续系数插值 | .09379 | .0415/.318 | 16.345 | .09570 | .1058/.401 | 16.211 |
| 学习可见性 + 一阶 Actor | .04892 | .0517/.288 | 18.750 | .04654 | .1058/.405 | 17.372 |
| 完整组合场，含高阶交互 | .05318 | .0517/.289 | 18.684 | .04763 | .1062/.405 | 17.245 |

对应原生部署率 **20.925 / 18.114 bit/s/Hz**。完整场通信损失 **10.7% / 4.8%**。恢复组 Phase P95 的组均值从闭式 **126.1° 降至 108.9°**，未见 RX 从 **125.9° 降至 108.6°**。有车减无车的场差分 NMSE（各组中位的汇总）从 **1.767→.745**（恢复）、**1.399→.374**（未见 RX）。其静态调制项从 **2.732→.342、2.673→.261**。高阶 Actor 的覆盖能量相对仅一阶从 **.597→.921、.553→.903**，同时有车评分的虚假 Actor 链路激活 **199→921、144→678**，相干 Actor 场误差没有改善。高阶覆盖率、本身的场精度和通信收益必须分别验收。 [配对与模型明细](../../artifacts/neural_wireless_environment_v2/model-composed/evaluation.json) · [一阶对照](../../artifacts/neural_wireless_environment_v2/model-visibility/evaluation.json)

深遮组的 LOS 去除 F1 为 **.937**。未见 RX 的退出前为 **.364**（闭式 .308）。恢复两组分别 **.712 / .256**，第二组闭式 .213，仍存在很强的包围盒误遮和参考支持差异。封存新布局仅通过同一物理 LOS 外推，CSI .356，ΔH .685/1.011，通信损失 40.2%。该栏是没有模态表的布局外推边界。 [遮挡及恢复回核](../../artifacts/neural_wireless_environment_v2/los-visibility-audit.json)

无车已见 RX 的组合网 CSI .00423、ΔH .0651/.223，同信息闭式 .00380/.0656/.223，局部插值 .00267/.0509/.257。未见 RX 无车的神经 CSI .01802，闭式 .01689。V2 没有证明静态神经系数优于闭式和局部插值。收益主要来自动态静态项可见性。绝对差分能量、三个实际 ΔH 能量区间及逐臂角度和错误在回执保留，低能量样本未删除。只在已知场景使用几何约束模型时，神经阶段才得到有意义的统计对照。

### 嵌套学习曲线

| 训练状态数 | 训练有车 CSI | 恢复有车 CSI | 恢复 ΔH 中位/P95 | 未见 RX 有车 CSI | 未见 RX ΔH 中位/P95 |
|---:|---:|---:|---:|---:|---:|
| 32 | .03031 | .04891 | .0567/.294 | .06705 | .108/.424 |
| 56 | .03859 | .05625 | .0527/.289 | .06260 | .105/.408 |
| 80 | .04771 | .05318 | .0517/.289 | .04763 | .106/.405 |

每个档位仅从自己的训练组构建模态。扩充使未见 RX 动态 CSI 改善 29%，恢复 CSI 与机械差分尾部没有相应的单调下降。训练集宏平均随加入不同、更难场景改变，不能当作在固定训练子集上的退化速率。组合网实际参数 **5,285**，GPU 训练峰值 allocated 约 **1.96 GB**，配对集很小，未进行宽度扫描。 [多档冻结训练](../../artifacts/neural_wireless_environment_v2/study-receipt.json)

## 6. 动作可信性与参考边界

固定预算恢复组的完整场预测选中两个原生最佳动作，Spearman 和 Kendall 均值 1.0，选择 regret 0。同一动作的波束 regret **2.339 bit/s/Hz**。未见 RX 的 Spearman **−.10**、Kendall **−.167**、Top-1/Top-2 各 .50，选择 regret **.485**，波束 regret **.517 bit/s/Hz**。实际长轨迹 8 个采样跨越新车完整路段的 **1.0–11.8 s**。使用已训练的站位与 UE 布局，固定权重进行零锚点推理，CSI NMSE 中位 **.02242**、部署率 **22.648 vs 24.705**（损失 **8.33%**），相邻采样差分中位 **.929**。这是新轨迹的稀疏物理回核，尚无逐 10 ms 的原生长轨迹等价证明。 [动作与部署明细](../../artifacts/neural_wireless_environment_v2/model-composed/evaluation.json) · [独立长轨迹得分](../../artifacts/neural_wireless_environment_v2/long-evaluation.json)

| 配对事件 | 100K 最优 | 200K 最优 | 独立有限几何并集最优 | 100K–200K Spearman | 100K Top-2 间隔 |
|---|---|---|---|---:|---:|
| 恢复 pair-10 | 平移 | 旋转 | 平移 | .2 | .140 |
| 深遮 pair-12 | 平移 | 联合 | 平移 | −.2 | .0668 |

两组在同物理端点采用相同 seed。最优与次优效用间隔均小于两预算实测相对 Control 收益的差异合计。100K/200K ΔH NMSE 三臂分别是 **.593/.727/.0775**、**.386/.678/.0878**。独立几何使用两预算及全臂有序表面并集，再以有限面、逐段可见性和 Jones 场计算复数 CSI。合并仅按重算后驻点和材料定义同一独立几何模态，原生两个档案及多重性完全保留。独立并集与 100K 的 ΔH 仍分别为 **.235/.337/.0429**、**.0916/.458/.0425**，表明不能把任一预算或独立并集视为全部物理真值。总体评价保留两个争议组。 [参考认证、传播支持和通信排名](../../artifacts/neural_wireless_environment_v2/reference-audit.json)

## 7. 完整环境性能与约束

沿用原机械积分器和 10 ms 步长。CPU 端小幅动作在已完成精确预飞且动作立即生效、无未来脚本事件时复用已验证快照。跨生效周期、有未处理事件或目标早于预飞终点走原流程。工作空间和姿态采用保守向量化，边界和近距离碰撞以原精确判据验证。反事实处理按请求向工作进程分发一次共享快照。高频返回走固定长度二进制端点，静止 UE 载荷缓存。GPU 端驻留传播表、从实际欧拉角构造旋转矩阵、计算动态几何与物理场，CUDA Graph 执行传播，局部观测和 MRT 奖励在 GPU 上形成。机械积分在 CPU，矩阵几何、场和通信在 L40。 [执行及保险条件](../../scripts/research/dcn2_mechanics.py) · [常驻过程](../../scripts/research/dcn2_device.py)

32 个反事实的机械位置、姿态、速度与控制器快照与 SharedWorld 逐位一致。另对 48 个连续小步逐步检查速度、角速度及其时间差分。非法工作空间、超速与重复事务被拒绝并恢复原快照。碰撞窄相检查回归通过。保持同一个冻结 V1 场和相同合法动作，紧凑路径在 655,360 个复数 CSI 元素及部分观测上逐值一致，MRT 奖励最大差 **1.91×10⁻⁶**。独立负载下的交错机械验证中，单动作参考中位由 **108.96 ms 降到 58.92 ms**。与原生采集并行时曾测到更高延迟，单独保存首轮负载结果。旧 V1 的计时负载和动作幅度也不同。工程收益以同轮精确对照为依据。 [同权重 CSI 与机械对照](../../artifacts/neural_wireless_environment_v2/benchmark-v1-compact.json) · [机械回归](../../tests/neural_wireless_environment_v2/test_mechanics.py)

| V2 复测动作数 | 完整中位 s | P95 / P99 s | 动作/s |
|---:|---:|---:|---:|
| 1 | .06284 | .07484/.07632 | 15.91 |
| 8 | .14249 | .14680/.14729 | 56.14 |
| 32 | .50839 | .50973/.50976 | 62.94 |
| 128 | 1.97813 | 1.98689/1.98754 | 64.71 |
| 256 | 3.93676 | 3.95907/3.96205 | 65.03 |

端到端每批先预热、计时重复 4 次。128 分支中机械与状态打包约 **1.784 s**、H2D 与设备位姿几何 **2.36 ms**、动态场及完整 CSI 约 **184.6 ms**、观测及 reward **3.23 ms**、D2H **.41 ms**。阶段分位数分别计算。单状态完整 CSI kernel 中位 **2.38 ms**，与 0.4 s 模拟时域的单分支响应独立报告。场和通信阶段 GPU 峰值 allocated/reserved **1.964/3.777 GB**（256 批后），详细 CPU RSS、初始化及分位数可见机器记录。 [独立负载复测](../../artifacts/neural_wireless_environment_v2/benchmark-v2-recheck.json) · [首轮并行负载](../../artifacts/neural_wireless_environment_v2/benchmark-v2.json)

### 连续压力

| 实际连续查询 | 物理时间 | 完整墙钟 | 单步中位 / P95 / P99 | 吞吐 | 原生调用 |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 10.0 s | 19.11 s | 18.81 / 20.52 / 45.32 ms | 52.32/s | 0 |
| 10,000 | 100.0 s | 196.33 s | 19.27 / 21.97 / 51.54 ms | 50.93/s | 0 |

两次均为在线生成合法机械命令、无目标 CSI 回放。1,000 步用原车速，10,000 步将外生车辆时钟减速到 0.1 倍走完同一档案空间路线。机械步长和约束一致。10,000 步的部分观测相邻变化 9,999 次，每步核验完整 GPU 张量有限，20 个抽检时刻回传完整场并与部分观测核对。末次 allocated/reserved 88.5/182.5 MB。100,000 步及其物理参考尚未测量。 [1,000 步结果](../../artifacts/neural_wireless_environment_v2/stress-1000-v2.json) · [10,000 步结果](../../artifacts/neural_wireless_environment_v2/stress-10000-v2.json)

## 8. 准入与后续计划

- **静态系数**。窄带严格 Oracle 证实可预测场的表示上限高，同时证明逆系数不唯一。持续路径内物理相位、方向图和极化已解释主要变化。下一步集中在具有物理支持证据的拓扑边界、稀疏可观测场约束与更稳健的连续样条系数。静态层按现有结果优先保留闭式/局部插值作为强基线。
- **动态场**。配对静态调制已取得独立精度收益。下一阶段针对静态三角面有效阴影和 Actor 自遮挡的范围损失定向补齐样本。应同时抑制混合模式虚假激活，并检查宽带信息是否提升可辨识性。未见区域的学习曲线支持继续研究，但恢复 ΔH、两组动作排序争议及长期反事实未达门槛。暂未启动 512 状态。按当前平均原生 15.71 s/状态估计，512 状态纯求解约 **2.23 GPU·h**，四卡理想稳态约 **33.5 分钟**。实测全流程还包括冷启动、预检、认证及失败重试，原始归档约 **884 MB**。优先用更小的一批交叉认证边界解决学习上限，再扩大。
- **系统**。1–5 ms 场读出目标已达，完整单步 10 ms 尚未达。最昂贵的是机械预检、积分及跨进程状态。保持原物理约束继续减少状态复制与任务调度。正式 World Action Model 训练还需要独立路线上的可靠收敛、真实部署动作和接近同精度的持续吞吐。当前可作为接口和压力测试后端。

## 9. 独立复现

以下为实验入口，已在现有两套 CUDA 环境运行，不涉及依赖变更。输出使用独立 V2 目录。历史工件和冻结平台模块保持原样。新增机械与数值检查 7 项通过，连同运行的历史检查累计 22 项通过，Ruff 通过。

~~~bash
cd /root/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
native=.venv-full/bin/python
pt=/root/anaconda3/envs/pointnet_gpu/bin/python
out=artifacts/neural_wireless_environment_v2-replay

"$native" scripts/research/dcn2_capture.py freeze --out "$out"
for card in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$card" "$native" -u scripts/research/dcn2_capture.py capture --out "$out" --lane "$card" &
done
wait
"$native" scripts/research/dcn2_data.py --out "$out"
CUDA_VISIBLE_DEVICES=0 "$pt" scripts/research/dcn2_oracle.py --out "$out/strict-span.json"
for method in closed local direct additive visibility composed; do
  CUDA_VISIBLE_DEVICES=0 "$pt" scripts/research/dcn2_fit.py fit \
    --data "$out/dataset" --out "$out/model-$method" --kind "$method"
  CUDA_VISIBLE_DEVICES=0 "$pt" scripts/research/dcn2_fit.py evaluate \
    --data "$out/dataset" --out "$out/model-$method"
done
for subset in 4 7; do
  CUDA_VISIBLE_DEVICES=0 "$pt" scripts/research/dcn2_fit.py fit \
    --data "$out/dataset" --out "$out/model-composed-$subset" --kind composed --count "$subset"
  CUDA_VISIBLE_DEVICES=0 "$pt" scripts/research/dcn2_fit.py evaluate \
    --data "$out/dataset" --out "$out/model-composed-$subset"
done
CUDA_VISIBLE_DEVICES=0 "$native" scripts/research/dcn2_reference.py capture --out "$out" --group pair-10 &
CUDA_VISIBLE_DEVICES=1 "$native" scripts/research/dcn2_reference.py capture --out "$out" --group pair-12 &
wait
"$native" scripts/research/dcn2_reference.py evaluate --out "$out"
CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn2_long.py capture --out "$out"
CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn2_long.py score --out "$out"
CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/dcn2_bench.py bench --version 2 \
  --pack "$out/dataset" --checkpoint "$out/model-composed/frozen.pt" --out "$out/benchmark-v2.json"
CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/dcn2_bench.py stress --version 2 \
  --pack "$out/dataset" --checkpoint "$out/model-composed/frozen.pt" \
  --count 10000 --out "$out/stress-10000-v2.json"
~~~
