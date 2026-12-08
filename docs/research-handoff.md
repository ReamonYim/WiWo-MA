# WiWo-MA 研究交接

## 从哪里开始

先恢复 Research 或 Full 资产，再用迁移冒烟入口验证历史权重可以在新目录加载。当前研究版本为 SS-NAES V3，正式平台目标、数字和适用范围见状态文档。高保真原生平台可运行，场景专属加速器处在科研验证阶段。 [迁移指南](server-migration.md) · [研究状态](research-status.md) · [最后一轮报告](scene_specific_action_evolution_v3/occlusion-recovery-coherent-field-v3.md)

## 为什么建立平台和加速器

真实机械动作改变端口和极化状态。静态城市与运动 Actor 同时改变站点间的传播可见性。原生 RT 能在这些状态上提供可复算的工程参考，密集 Full64 查询的成本使其难以承担数百万次在线交互。因此保留原生 RT 用于离线标注和验证，在线研究比较场景专属确定性物理读出和学习算子。

## 历史路线与对照

1. PNWO 使用有限面、驻点、Jones 传输和显式相位重建复场。连续、锚定及 CIR 算子对静态表示和局部读出进行了大量受控比较。候选支持不完整时，学习 Jones 增益无法恢复缺失传播。 [历史索引](neural-operators.md)
2. DC-NWFS V1 建立常驻场景绝对场和物理分解。V2 扩展共享模态与物理校准。V3 引入冻结核分析与实际车辆网格。V4 验证连续空间与 Actor 场、有限候选和独立物理复核。几何读出、载频相位、极化和宽带相干叠加的数值精度获得验证。改善静态拟合对遮挡边界的动作差分帮助有限。 [DC-NWFS V4](neural_wireless_environment_v4/continuous-spatial-certified-actor-field.md)
3. SS-NAES V1 比较绝对场、确定性 CIR、递归增量、动作专家和混合演化。原生 Anchors 用于初始状态。自由滚动中误差会累积，递归方法尚未稳定优于确定性 CIR。 [V1](scene_specific_action_evolution_v1/scene-specific-neural-action-evolution-simulator.md)
4. SS-NAES V2 对原生多重性、跨动作认证及动态相干场进行拆解。同物理终态的独立复场一致。原生重复记录造成微动作差分偏差，受控诊断只对已匹配模式成立。 [V2](scene_specific_action_evolution_v2/cross-action-certified-dynamic-field-v2.md)
5. SS-NAES V3 建立事件局部更新和动态支持认证，显式分离持续场、Actor 新生和消失、静态遮挡与恢复及高阶动态场。64 面元表覆盖不足。复系数和候选网络没有获得稳定的部署收益，冻结确定性恢复层。10,000 步可无在线 RT 运行，完整时延、ΔH 尾部和动作排序仍低于验收要求。 [V3](scene_specific_action_evolution_v3/occlusion-recovery-coherent-field-v3.md)

## 原始证据和保护

始终保留 Raw100K、配对 Raw200K、独立部分认证场、未决原生项和相干交叉项。保留封存路线的划分与字节。只应用已验证的等价路径移植，归档 JSON 和源文件 SHA 保持原样。比较 GPU 与 CPU、同物理终态、MRT/RZF 部署回报、10 ms 差分和 0.4 s 完整反事实步。压力测试的运行稳定性与物理回核精度分别评价。新增运行需要独立目录，模型和物理参考变化需要新回执。 [验证指南](validation.md) · [复现指南](reproduction.md)

## 下一方向（Proposed / Not Implemented）

Scene-Specific Compiled Wireless Propagation Operator。拟离线编译合法连续域的传播支持，用当前 TX、RX、机械状态和车辆位姿检索保守候选。研究按需精确复核、静态和动态增量更新、GPU 局部读出与可选学习型资产压缩。首要证据是遗漏的已认证动态复场、10 ms 差分和真实通信动作排序。当前快照尚无此新算子的实现。WAM 开发另需平台验收和用户明确授权。
