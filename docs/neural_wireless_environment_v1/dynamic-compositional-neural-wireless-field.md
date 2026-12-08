# DC-NWFS：Full64 连续场与闭环环境试验

## 1. 研究结论

在 Town02 Full64 上实现了场景常驻的连续复数信道算子。运行时只接收机械终态、TX/RX 端口位姿和车辆位姿，生成全部 \(40\times64\times64\) 复数 CSI。查询无需当前 CSI/CIR、原生路径、候选校验或 Sionna RT。L40 常驻完整信道读出中位 **1.71 ms**；包含机械推进、状态传输、观测和奖励的 128 个合法动作端到端中位 **3.919 s**，吞吐 **32.66 动作/s**。单动作分支中位 **145 ms**。同一连续 1,000 步压力测试从 59.48 s 缩短至 30.05 s。 [完整研究回执](../../artifacts/neural_wireless_environment_v1/study-receipt.json) · [端到端测量](../../artifacts/neural_wireless_environment_v1/live-resident.json)

**当前版本适合接口开发和物理场研究，尚未达到 Wireless World Action Model 的正式训练准入。** 局部固定接收布局的未见机械姿态 CSI NMSE 为 0.00395，动作 ΔH 中位/P95 为 0.338/0.641，动作收益 Spearman 为 −1.0。未见接收区域 CSI NMSE 为 0.03268，真实车辆恢复场为 0.20998，后者部署 Sum-rate 损失约 25.7%。这些是严格 Full64 的开发诊断，评估包含三类不同划分。 [静态](../../artifacts/neural_wireless_environment_v1/static-physical/results.json) · [未见 RX 区域](../../artifacts/neural_wireless_environment_v1/static-physical/region.json) · [动态](../../artifacts/neural_wireless_environment_v1/dynamic-physical/results.json)

## 2. 技术调研与表示选择

| 文献 | 原文方法与口径 | 对本轮的影响 |
|---|---|---|
| Wi-GATr，ICLR 2025 | 等变几何 Transformer 从三角面和端点预测传播特征，考察场景泛化。速度对照为一个验证房间、2 个 TX 和两个各 1,637 点的 RX 网格，Wireless InSite 计时排除几何预处理。 | 共享连续位置与方向，城市网格只在初始化时编译。 |
| Photon Splatting，arXiv:2507.04595 | 表面 photon、方向特征及可微投影生成 CIR。沿 65 个 RX 位置评价 CIR，另报 900 RX 约 30 ms。Bistro 训练 184 个 TX、测试 29 个 TX，每 TX 1,000 个 RX。另有预测波束在 RT 通道部署。 | 离线表征与在线端点配置解耦。镜面驻点与复数相位须随动作复测。 |
| Stochastic Neural Ray Tracing，ICML 2026 | 学习随机输运中的材料相关衰减与无线相互作用，保留 RT 式传播可组合性；实验包括真实通信和感知平台。 | 以局部交互描述动态变化，同时把传播采样成本计入在线预算。 |
| NeWRF，ICML 2024 | 从稀疏观测恢复连续辐射场，经射线积分生成相干信道。 | 同场景连续查询合理；Full64 的射线积分需另行验证成本。 |
| NeRF²，ACM MobiCom 2023 | 连续体场表示复数场，沿射线累计体素响应，可按发射位置条件化。 | 本轮用各端点共享的显式镜面距离，减少沿射线的重复计算。 |
| WRF-GS，arXiv:2412.04832 | 用 3D 高斯基元及学习交互表示无线辐射场。 | 渲染效率和微动作相位分别验收。 |
| Rethinking Channel Estimation for Fluid Antenna Systems，arXiv:2610.36787 | 稀疏已观测信道的连续孔径逆重建，使用投影 Helmholtz、谱截断与算子学习。这里只引用核实到的公开预印本。 | 保留连续相位和频率离散共享；本轮不能使用目标状态的稀疏真实观测。 |

[Wi-GATr 正式原文](https://openreview.net/pdf/0f8ed49d70b5a9df054d711c651a243b7060e2fa.pdf) · [Photon Splatting 原文](https://arxiv.org/html/2507.04595v1) · [SNRFT 正式原文](https://proceedings.mlr.press/v306/bu26d.html) · [NeWRF 正式原文](https://proceedings.mlr.press/v235/lu24j.html) · [NeRF² DOI](https://doi.org/10.1145/3570361.3592527) · [WRF-GS 原文](https://arxiv.org/abs/2412.04832) · [FAS 原文](https://arxiv.org/html/2610.36787v1)

与此前 CST-NO 的场景摘要残差相比，新模型用真实表面、材料及移动驻点读出连续场。训练侧 CIR 只用于一次离线编译和系数拟合。V2/V3 在线锚点和 V4 逐候选有限面验证已经从查询路径移除。不同城市可独立编译。本轮的证据限于 Town02 的局部场及单车受控事件。该表示仍受离线模态跨度限制，尚未证明能生成训练覆盖外的任意传播场。 [场编译](../../scripts/research/dcn_data.py) · [传播与神经读出](../../scripts/research/dcn_field.py)

## 3. 数据、物理配置及区划

| 数据来源 | 实际内容和用途 |
|---|---|
| Corpus-504 Full64 | 审计 Train 48、Validation 6 状态，完整 CIR 分别 33、1，训练含 5 个 UE 布局。保留为异分布归档。 |
| Dynamic-144 | 审计 Train 72、Validation 36，均有完整 CIR，4/2 个 BS 和 UE 布局。仅用于历史基准和元数据复核。 |
| V3 / V4 | 复用已开放的 V3 一条轨迹，入遮前、深遮、恢复 12 个 Full64 状态，前两组训练、恢复组验证。V4 评估用于同组历史对照。 |
| 新静态 Town02 | 8 组 32 状态，在同一地图中去除 Actor。5 组 20 状态拟合，1 组 4 状态验证未见 MA 姿态，2 组 8 状态在未见 RX 平移区域评价。 |
| 新参考复核 | 追加静态验证组四个同物理状态的 200K 求解，单独用于参考不确定性诊断。 |

实际配置为 2.8 GHz、64 音调、间隔 30 kHz、带宽 1.92 MHz。阵列间距 53.53 mm，2×2 发射面板，TX tr38901/V，RX iso/V。物理空间端口为 64 TX、40 UE、每 UE 1 RX。原生状态为 [40,1,64,64] complex64，时序约定为 [time,UE,RXport,TXport,F]。冻结工程协议为 LOS 加最多三次镜面反射、每源 100K 射线、seed 42、块宽 4、最大路径数 1,000,000，synthetic_array 为 false。CIR 原生记录保持多重性。静态及复用动态状态的 CIR→CFR 重建最大 NMSE 为 **3.73×10⁻¹⁴ / 3.74×10⁻¹⁴**，各端点、配置、原始文件均完成核验。 [档案审计](../../artifacts/neural_wireless_environment_v1/archive-audit.json) · [冻结采集](../../artifacts/neural_wireless_environment_v1/plan.json) · [静态数据清单](../../artifacts/neural_wireless_environment_v1/static-pack-8/manifest.json) · [动态数据清单](../../artifacts/neural_wireless_environment_v1/dynamic-pack-8/manifest.json)

每个静态组保持共同 RX 状态与物理时间，包含 Control、0.5 mm 平移、0.4° 旋转及四面板联合动作。两个未见 RX 区域把同一布局平移 \((45,-29)\) mm 或 \((-55,42)\) mm，整组隔离。动作经过原机械约束。原生射线设备及几何配置未包含面板互耦或电磁自遮挡。在固定接收端 的验证组，48 个未动端口的配对 CSI NMSE 最大 **3.06×10⁻¹⁵**，支持在当前协议下按 UE/面板共享模态，然后按真实端口分别重算姿态和距离。同轨迹的动态组验证限于未见事件，尚无未见路线验证。封存的 V3 两条路线及 Dynamic-144 Test 信道均未用于构场、训练或选择。 [端口分解审计](../../artifacts/neural_wireless_environment_v1/archive-audit.json)

四张 L40 完成 32 个新状态。最慢 lane **300.17 s**，累计四 lane **1,190.18 s**，稳态完整 CSI/CIR 求解中位 **12.23 s**、各卡冷场景初始化 151.5–155.2 s。四次重复姿态的 200K 诊断 **89.28 s**。总共 **36 次**新 RT 调用、32 个不同物理状态、约 **0.355 GPU·h** 的进程聚合时间，包含机械准备和存档验证。原始静态/复核档案约 **84.23/10.58 MB**，峰值 allocator watermark **8.20 GB**。使用现有准入回执和完整路径落盘，保留原始数据与历史工件。 [原始成本](../../artifacts/neural_wireless_environment_v1/study-receipt.json) · [200K 复核](../../artifacts/neural_wireless_environment_v1/reference-static-200000/run.json)

## 4. 显式传播与训练

离线阶段把有序平面链从训练 CIR 中编译到 UE/面板。静态平面按法向、平面偏移及材料合并共面三角面；动态平面在车体局部坐标系保留物体身份。每个 UE/面板存 LOS 及最多 8 个反射模态，片段总长最高三阶。编译得到 653 个静态实验用平面、617 个动态实验用平面。动态表中包括 11 个一阶车辆和 83 个建筑–车辆或车辆多阶模态槽。合并时先移除各原生 tap 的载频相位，再相干累加其复系数，禁止按原生记录数直接缩放。标识的量化用于离线分箱，物理读出用 FP64 平面。 [表编译](../../scripts/research/dcn_data.py)

对于有序平面依次计算
\[
I_0=x_{\mathrm{TX}},\quad
I_j=I_{j-1}-2(n_j^\top I_{j-1}-d_j)n_j,\quad
L_m=\|x_{\mathrm{RX}}-I_k\|_2.
\]
对有效镜面链，像点给出随端点连续变化的总路径长。逆向恢复各段方向后执行端口方向图、矢量极化及逐级 TE/TM Jones 作用。第 \(m\) 个模态
\[
H_m(f)=c_{\theta,m}(x_{\rm TX},R_{\rm TX},x_{\rm RX},R_{\rm RX},E)
\,\frac{\lambda}{4\pi L_m}J_m\,e^{-j2\pi(f_c+f)L_m/c}.
\]
物理距离和相位约简为 FP64，Jones 为 complex128，CFR 输出 complex64。场系数用训练记录闭式最小二乘初始化，神经分支在同一表征上输出连续复系数。输入含连续坐标、实际姿态、几何方向及每个 UE/面板共享的八维特征，末层零初始化。对照包括闭式常系数、同信息位置 IDW、直接坐标网络、多尺度直接网络和冻结载频相位。 [物理场](../../scripts/research/dcn_field.py) · [训练与评估](../../scripts/research/dcn_fit.py)

动态平面先随车体姿态变换，再与静态建筑复合。全静态模态重新计算段交点并使用车体包围盒近似遮挡；混合模态使用车体真实材料，当前未在线验证每个车体驻点的有限范围。车位、UE 和静态场通过反事实动作共享，端点与姿态随动作直接更新。绝对 CSI 与有下限的 ΔH 作为不同训练项。弱链路罚项使用训练参考，部署不使用目标支持屏蔽。报告保留了全部低能量动作。另实现按真实连续驻点和去载频时的模态复系数进行中间监督的 3,554 参数对照。 [驻点监督](../../scripts/research/dcn_local_modal.py)

## 5. Full64 精度与动作反馈

静态验证为同一 RX 布局下未见 MA 姿态，1 组、4 状态、3 个 Control/Action 差分。CSI 全局 NMSE 按参考总能量加权，括号为逐状态 Median/P95。对幅值超过各参考峰值 \(10^{-4}\) 的复数元素报告相位。所有 Sum-rate 为预测信道生成的均匀功率 MRT 实际部署到原生 CSI。原生波束均值 **25.112 bit/s/Hz**。

| 静态方法 | 参数量 | CSI NMSE（Median/P95） | ΔH Median/P95 | Phase P95 | 部署 Sum-rate |
|---|---:|---:|---:|---:|---:|
| Coordinate 直接 CSI | 19,520 | .54628 (.54627/.54757) | .94564/1.00591 | 165.8° | 11.296 |
| 多尺度直接 CSI | 21,824 | .54166 (.54186/.54258) | .92917/.96702 | 165.8° | 10.939 |
| 固定载频相位神经场 | 14,674 | .00954 (.00943/.00984) | .35808/.65298 | 44.0° | 23.952 |
| 闭式系数与物理读出 | 0 | .00383 (.00387/.00390) | .33697/.64244 | 28.7° | 24.532 |
| 同信息 IDW + 物理相位 | 0 | .00266 (.00276/.00285) | .48932/.64264 | 18.5° | 24.697 |
| 物理神经场 | 14,674 | .00395 (.00399/.00402) | .33831/.64089 | 29.2° | 24.508 |
| 物理神经场，驻点监督 | 3,554 | .00384 (.00388/.00391) | .33735/.64243 | 28.9° | 24.524 |

第二种子的物理神经场 CSI/ΔH 中位为 .00397/.33882，独立学习收益未证实。反射模态上限从 2 增至 8，CSI .00700→.00395，ΔH P95 .64291→.64089。训练数据从 2 组增至 5 组时，每次从自己的训练侧重编译表征，CSI .00510→.00395、ΔH 中位 .42779→.33831，尾部仍约 .64。去掉 ΔH 权重后 CSI .00383、ΔH 中位 .34116、部署率 24.432；弱链路罚项的变化小于当前显示精度。训练态神经场 CSI .00491，IDW 拟合点 .00003。 [完整消融、学习曲线、种子及逐动作明细](../../artifacts/neural_wireless_environment_v1/study-receipt.json)

两组未见 RX 区域的神经场 CSI .03268、ΔH .496/.885、部署率 22.998，无学习同物理基 .03221/.498/.885、22.981；冻结载频相位后 CSI 1.433。冻结 64 点模型直接在同一频率网格的 32/16 个间隔音调读出，与从 64 点输出抽取的最大差 **2.80×10⁻⁹**。这是同载频和同物理场的离散读出。新载频、新带宽、阵列分辨率和更大范围 UE 位置仍需物理标签。 [区域明细](../../artifacts/neural_wireless_environment_v1/static-physical/region.json) · [频率与 CPU/CUDA](../../artifacts/neural_wireless_environment_v1/static-physical/replay-region.json)

| 车辆恢复验证，同一路线留出事件 | CSI NMSE | ΔH Median/P95 | Phase P95 | 部署 Sum-rate |
|---|---:|---:|---:|---:|
| Coordinate 直接 CSI | .64800 | .994/1.000 | 167.1° | 8.866 |
| 无学习动态物理模态 | .21309 | .955/.973 | 101.4° | 17.952 |
| 加性动态场，无包围盒调制 | .20195 | .823/.870 | 100.5° | 19.519 |
| 保留调制的静态场，无车辆反射块 | .20994 | .793/.821 | 111.5° | 17.940 |
| 可见性和混合模态神经场 | .20998 | .799/.829 | 115.7° | 17.719 |
| 驻点监督模型 | .21247 | .953/.973 | 99.1° | 17.947 |

原生波束组均值 **23.842**。新动态场选对了四个候选中的原生最佳旋转，Spearman 0.8，但该动作实际部署的波束损失 **6.17 bit/s/Hz**。静态已见 RX 布局的动作排序完全反转，代理选 0.5 mm 档，原生最佳为联合动作。原生选择 regret .0746，包含波束损失的合计 regret .644。两个未见 RX 区域中，代理自评的速率分别比真实部署高 .916、.931。已有短候选动作失败案例，长期闭环策略利用程度尚未验证。相同恢复组上 V4 带 Control CIR 的确定性局部基线，逐状态 CSI NMSE .199–.202，三个 ΔH 为 .0683/.9652/1.010；V4 的 13.736 是该方法选中动作的部署值，不能和上表四状态均值直接比较。 [静态回核](../../artifacts/neural_wireless_environment_v1/static-physical/replay-validation.json) · [动态回核](../../artifacts/neural_wireless_environment_v1/dynamic-physical/replay-validation.json) · [同组 V4](../../artifacts/neural_sim_v3/production-01/dynamic-propagation-support-v4/pilot.json)

相同端点的三种原生车位中 LOS 链路数 **2,390→2,353→2,428**，一、二、三阶 Actor 记录均出现。深遮到恢复有 99 个 LOS 链路重现、24 个消失，42 条 Actor 链路新生、62 条消失。直接叠加无车静态场和原生 Actor CIR 后，仍有环境变化能量的 **99.1%–99.7%** 未解释。背景差包含遮挡、传播发现和原生多重性。新神经场在恢复组的 Actor 链路能量召回为 23.8%，精确率 .10。动作内的 1 个新生和 4 个消失事件均未检出。包围盒调制虽改善部分 ΔH，但降低了部署 Sum-rate；动态可见性和车辆—建筑交互尚未达到可信程度。 [同端点原生动态分解](../../artifacts/neural_wireless_environment_v1/dynamic-composition-audit.json) · [Actor 事件和误差尾部](../../artifacts/neural_wireless_environment_v1/dynamic-physical/results.json)

## 6. 相干模态 Oracle 与可信参考

在固定接收布局的静态验证组，训练表征加其匹配到的原生复场，四个状态的 CSI Oracle 约 **6.4–6.9×10⁻⁶**，按真实镜面像点重算几何距离后的额外误差约 **2×10⁻⁷**。三个 ΔH Oracle 分别为 .000888、.001207、.0000128。局部表征基本覆盖传播，剩余误差主要与复系数变化、可见性和原生多重性有关。车辆恢复组 Oracle CSI .00395–.00414，0.5 mm 动作 ΔH Oracle 仍为 **.3950**，旋转 .000331、联合 .00579。弱小动作在动态条件下存在重要未表示场。Oracle 使用训练编译后的固定表，并只在拟合完成后读取验证原始复场。 [静态相干分解](../../artifacts/neural_wireless_environment_v1/static-span-oracle.json) · [动态相干分解](../../artifacts/neural_wireless_environment_v1/dynamic-span-oracle.json)

静态验证组同 seed 的 100K/200K CSI NMSE **.11948–.12250**，三个 ΔH NMSE **1.609、3.091、.418**。其 100K ΔH 绝对能量分别为 \(3.53\times10^{-5}\)、\(6.23\times10^{-6}\)、\(7.19\times10^{-4}\)。Control 的匹配项漂移约 \(9.1\times10^{-9}\)，新/失身份能量 .01240/.01934，同身份槽数变化 .09272，交叉与舍入项 −.00408，总计 .12039。各状态差异能量最大的 12 个有序链均有有限面、逐段可见性和独立反射定律证书。证书覆盖几何及单项 Jones 响应，无法据此认证或删除每条数值多重记录。100K 和 200K 的原生动作排序 Spearman 为 **−0.8**，原生最佳由联合动作变成 Control。切换预算后，仅沿用旧参考最佳动作的 regret 为 .295 bit/s/Hz；直接把同一冻结模型部署到 200K 后，CSI/ΔH 中位口径为全局 .12271/中位 .74327，部署速率 15.230。100K 标签继续用作冻结工程参考，200K 和物理认证用于报告不确定性。在同一 100K 下 Oracle 明显更准，跨预算差异不能解释全部模型误差。 [实际跨预算复核](../../artifacts/neural_wireless_environment_v1/reference-static-200000/run.json) · [有序链证书及交叉项](../../artifacts/neural_wireless_environment_v1/static-reference-attribution.json) · [冻结场跨预算通信复核](../../artifacts/neural_wireless_environment_v1/field-budget-sensitivity.json) · [历史 1M/2M 不确定性](../../artifacts/neural_sim_v3/production-01/corpus-504/accelerated/physics-study/pnwo-identity/high-budget-gate.json)

## 7. 端到端速度与环境交互

复用 SharedWorld、四进程精确机械推进和 V4 端点复用。补测 8 个动作及 Control，优化版与逐条隔离执行的机械终态及控制器快照完全一致，完整 CSI 最大差 **4.34×10⁻¹⁹**、ΔH 差 **1.21×10⁻¹⁹**、有效复场最大相位差 **1.49×10⁻¹²°**。有限面端点检查从 805,120 降到 161,024。新静态/动态神经场 CPU/CUDA 最大差分别 **2.08×10⁻⁹ / 2.83×10⁻⁹**。CUDA Graph 在全部测试批量上与 eager 完整 CSI 逐值相等。 [V4 全复数等价](../../artifacts/neural_wireless_environment_v1/v4-phase-parity.json) · [新算子 Graph 回归](../../artifacts/neural_wireless_environment_v1/graphs.json)

| 合法动作批量 | 完整 GPU 场读出 ms | E2E 全量 CSI 回传 s | E2E Graph 全量 CSI 回传 s | E2E Graph + GPU 观测/奖励 s | P95/P99 s | 动作/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.71 | .181 | .164 | .145 | .152/.153 | 6.88 |
| 8 | 7.69 | .420 | .371 | .271 | .304/.307 | 29.54 |
| 32 | 30.66 | 1.528 | 1.371 | .987 | .991/.991 | 32.41 |
| 128 | 122.55 | 5.732 | 5.493 | 3.919 | 3.931/3.932 | 32.66 |

纯读出预热 3 次、重复 11 次并同步 GPU；每批端到端预热后重复 3 次，P95/P99 为短基准描述性统计。模拟时间每个反事实动作 0.4 s，表中为墙钟时间。GPU 端保留完整 CSI，再构造允许的 40 UE×4 TX×8 音调部分观测及 MRT 奖励。与原 CPU 观测逐值相等，reward 最大差 **3.81×10⁻⁶ bit/s/Hz**。128 动作机械与状态传输中位约 **3.72 s**，场读出 **.123 s**，姿态编码 .046 s，H2D 连同反序列化 .0085 s，D2H .00048 s，GPU 观测/奖励 .0048 s。场景和历史准备约 .6–.7 s，机械池 .16 s，CUDA 子进程约 1.8 s，模型驻留读入约 .02–.04 s，首次观测另外计入。128 动作 GPU 峰值 allocated/reserved **.827/2.139 GB**。 [Eager 全场回传](../../artifacts/neural_wireless_environment_v1/live.json) · [Graph 全场回传](../../artifacts/neural_wireless_environment_v1/live-graph.json) · [GPU 常驻观测及奖励](../../artifacts/neural_wireless_environment_v1/live-resident.json)

静态、动态网络分别 14,674、15,698 参数，共享场参数各 5,120。压缩后的静态/动态几何表分别 49.8/46.9 kB，展开的 GPU 表各约 4.77 MB。精简部署权重 **585/468 kB**，与各自训练权重在同样的 Full64 验证批次逐值一致。数据读入、拟合和评分的 CUDA 作业聚合墙钟 **81 s**，训练阶段峰值 allocated 约 **1.38 GB**。 [静态部署](../../artifacts/neural_wireless_environment_v1/static-physical/deployment.json) · [动态部署](../../artifacts/neural_wireless_environment_v1/dynamic-physical/deployment.json)

环境实现了 reset、step、部分观测、完整信道、奖励、clone/restore 和反事实批处理。传播通过可切换回调注入，本轮完整环境实测使用神经场；原生和现有快物理继续保留独立基准脚本。同一动作序列的两次 1,000 步连续试验各推进 **10.0 s** 的物理时间。全量回传墙钟 **59.48 s**，单步中位/P95 **56.17/60.58 ms**；Graph + GPU 观测奖励墙钟 **30.05 s**，中位/P95 **27.29/31.94 ms**。前者逐步核验完整 CSI 有限，后者 GPU 逐步检查完整 40×64×64 张量，抽取 10 步回传完整场并核对部分观测。两次原生 RT 调用 **0**。后者百步和千步 CUDA 峰值均为 **64.2/161.5 MB**，主进程峰值 RSS 由约 133 MiB 到 137 MiB。车辆真实轨迹长 11.9 s。未拼接重置轨迹来代替 10,000/100,000 次连续测试，也没有完成长序列的逐步原生回核。 [环境接口](../../scripts/research/dcn_env.py) · [全量回传连续运行](../../artifacts/neural_wireless_environment_v1/stress-1000.json) · [GPU 常驻连续运行](../../artifacts/neural_wireless_environment_v1/stress-1000-resident.json)

| 交互数 | 原生串行天，16.12 s/状态 | V4 128 分支吞吐折算天 | 新场单分支串行天 | 新场 128 分支吞吐折算天 |
|---:|---:|---:|---:|---:|
| 100,000 | 18.66 | .332 | .168 | .0354 |
| 1,000,000 | 186.57 | 3.317 | 1.681 | .3544 |
| 10,000,000 | 1,865.74 | 33.17 | 16.81 | 3.544 |

V4 使用 36.68 s 的 128 动作端点复用测量，未加稀疏采集；新场采用上表 0.4 s 时域的单分支和批量结果。批吞吐不代表一条自适应串行闭环。按本轮原生及 CUDA 拟合进程聚合约 1,360 s 计算，纯时间收支约 85 次单状态交互。**同精度摊销点仍未建立。** 已证实的收益包括离线表征、精确批量机械、CUDA Graph、场常驻和减少完整 CSI 回传。模型没有取得相对于同模态确定性系数的精度优势。 [历史 V3 采集与机械](../../artifacts/neural_sim_v3/production-01/cir-continuous-operator-v3/live-same-accuracy.json) · [历史 V4 端到端](../../artifacts/neural_sim_v3/production-01/dynamic-propagation-support-v4/live-deduplicated.json)

## 8. 后续投入判断

1. **替代能力。** 已实现连续无锚点的 Full64 查询。动态 CSI、ΔH 尾部及波束部署精度未通过常规 RT 替代门槛。
2. **速度。** 纯场达 1–5 ms 档，当前 0.4 s 单分支离 10 ms 仍约 14.5 倍。剩余成本主要在机械推进及状态传输。CUDA 观测和奖励已产生可核验的工程收益。
3. **CSI 与动作。** 局部静态 CSI 达标，未见 RX 区域和动态相位受限。ΔH、通信排序及部署仍需相同参考下的独立验证。
4. **表示与监督。** 本地静态模态跨度由 Oracle 确认。优先学习经独立认证的连续复系数与有效可见性，而非扩大普通残差；动态场需要足够的车辆和静态—动态复数交互支撑。提高已表示模态的容量不能补回跨事件遗漏。
5. **数据是否扩大。** 2→5 组和 2→8 模态显示局部 CSI 可以改善，但绝对和差分指标方向不完全一致。下一块约 128 状态应使用固定端点的有车/无车、密集车姿配对，增加同载频 \(\lambda/32\)、\(\lambda/8\) 位移和正负旋转，按整事件和 RX 区域分组。对边界处高能量链保留原生记录和有限面证书。按 2.63 MB/状态和 12.23–16.12 s/状态估计，128 状态约 337 MB、纯求解 .43–.57 GPU·h，另计冷启动、认证和重试。局部 ΔH、未见区及动态事件通过后再考虑 512/2,048/8,192。隔离既有封存轨迹。
6. **World Action Model。** 当前接口和压力测试可用，正式训练尚未准入。现有小候选集已出现错误排序和速率乐观估计。需要新整轨迹验证和同通信质量下的持续环境效率。

## 9. 复现及回归

以下是已运行路径的独立复现方式，正式工件和历史模型原样保留。采集、训练使用已有两套解释器及内置校验、资源预算、原子状态提交和续跑。工作区未提供 Git 元数据，研究通过独立模块与工件目录隔离。新增相位、极化、三阶镜像、刚体车体、可见性和批量独立性及策略观察边界检查 **5 passed**，相关历史回归 **22 passed、1 skipped**。Ruff 通过。 [新测试](../../tests/neural_wireless_environment/test_fields.py) · [研究回执与源码哈希](../../artifacts/neural_wireless_environment_v1/study-receipt.json)

~~~bash
cd /root/project/WiWo-MA
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
native=.venv-full/bin/python
torch_python=/root/anaconda3/envs/pointnet_gpu/bin/python
study=artifacts/neural_wireless_environment_v1-replay

"$native" scripts/research/dcn_capture.py freeze --out "$study"
for card in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$card" "$native" -u scripts/research/dcn_capture.py \
    capture --lane "$card" --out "$study" &
done
wait
"$native" scripts/research/dcn_data.py static --out "$study"
"$native" scripts/research/dcn_data.py dynamic --out "$study"
CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/dcn_reference_probe.py --out "$study"
"$native" scripts/research/dcn_reference_attribution.py --out "$study"

for cohort in static dynamic; do
  CUDA_VISIBLE_DEVICES=0 "$torch_python" scripts/research/dcn_fit.py fit \
    --pack "$study/$cohort-pack-8" --kind physical --epochs 50 --seed 42 \
    --out "$study/$cohort-physical"
done
CUDA_VISIBLE_DEVICES=0 "$torch_python" scripts/research/dcn_fit.py assess \
  --pack "$study/static-pack-8" --checkpoint "$study/static-physical/checkpoint.pt" \
  --fold region --out "$study/static-physical/region.json"
CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn_env.py benchmark \
  --pack "$study/dynamic-pack-8" --checkpoint "$study/dynamic-physical/checkpoint.pt" \
  --graphs --resident --out "$study/live-resident.json"
CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn_env.py stress \
  --pack "$study/dynamic-pack-8" --checkpoint "$study/dynamic-physical/checkpoint.pt" \
  --steps 1000 --out "$study/stress-1000.json"
CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn_env.py stress \
  --pack "$study/dynamic-pack-8" --checkpoint "$study/dynamic-physical/checkpoint.pt" \
  --steps 1000 --graphs --resident --out "$study/stress-1000-resident.json"
"$torch_python" -m unittest discover -s tests/neural_wireless_environment -v
"$native" -m pytest -q tests/neural_sim_v3/test_cir_continuous_operator.py \
  tests/neural_sim_v3/test_dynamic_propagation_support.py \
  tests/neural_sim_v3/test_acquisition_admission.py tests/platform/test_polarized_paths.py
~~~
