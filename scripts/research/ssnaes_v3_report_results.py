"""Update the measured results table from the persisted study outputs."""


import numpy as np

from dcn4_city import read
from ssnaes_v3_common import OUT, ROOT

MARK="<!-- ssnaes-v3-measured -->"


def fmt(x):
    return "未测" if x is None else f"{x:.5g}"


def report(out):
    path=ROOT/"docs/scene_specific_action_evolution_v3/occlusion-recovery-coherent-field-v3.md"
    text=path.read_text().split(MARK,1)[0].rstrip()+"\n\n"
    rows=[MARK,"## 冻结后精度、动作排序与系统测试",""]
    freeze=out/"fit/frozen.json"
    if freeze.exists():
        f=read(freeze)
        selected=f["selected"]
        rows+=['冻结方案为 `'+selected+'`。验证选择分数为 '+fmt(f["scores"][selected])+
            "。同一验证协议下，V2 确定性基线分数为 "+fmt(f["scores"]["physics-v2"])+"。","",
            "| 模型 | 参数量 | 训练时间 s | 验证分数 |","|---|---:|---:|---:|"]
        for k,v in f["models"].items():
            rows+=[f"| {k} | {v['parameters']} | {fmt(v['seconds'])} | {fmt(v['validation_score'])} |"]
        rows+=["","候选提议模型的验证分数为认证能量召回，其余模型为验证误差。权重与预算均由冻结记录约束。",""]
    path_eval=out/"evaluation.json"
    if path_eval.exists():
        data=read(path_eval)["results"]
        methods=["V2-physics","V2-frozen-neural","recovery","mixed","geometry-budget-32","neural-proposal-32",
                 "coefficient-12-joint-4","coefficient-32-joint-4","coefficient-80-joint-4","dynamic-32-joint-4","full-32-raw-4"]
        rows+=["| 留出事件 | 方法 | Raw100K CSI NMSE | ΔH Median / P95 / P99 | Phase P95 ° | 部署 MRT / 原生 MRT |",
               "|---|---|---:|---:|---:|---:|"]
        for name,d in data.items():
            if d["kind"]=="event":
                for k in methods:
                    r=d["methods"][k]["raw"]
                    delta=" / ".join(fmt(r["delta_NMSE"][i]) for i in ("median","p95","p99"))
                    rows+=[f"| {name} | {k} | {fmt(r['CSI_global'])} | {delta} | {fmt(r['phase_P95_deg'])} | "
                           f"{fmt(r['MRT']['deployed']['mean'])} / {fmt(r['MRT']['native']['mean'])} |"]
        rows+=["","| 反事实组 | 方法 | 参考 | Spearman | Kendall | Top-1 | 动作 regret | 波束 regret |",
               "|---|---|---|---:|---:|---:|---:|---:|"]
        for name,d in data.items():
            if d["kind"]=="fork":
                for label in ("V2-physics","recovery","mixed"):
                    for ref,r in d["methods"][label].items():
                        rows+=[f"| {name} | {label} | {ref} | {fmt(r['Spearman'])} | {fmt(r['Kendall'])} | {int(r['top1'])} | "
                               f"{fmt(r['selection_regret'])} | {fmt(r['beam_regret'])} |"]
        rows+=["","| 一阶候选预算 | 模态召回 | 能量召回 | 遗漏相干能量 |",
               "|---:|---:|---:|---:|"]
        frame=[f for d in data.values() for f in d["coverage"].values()]
        for budget in (8,16,32,64):
            q=[r[str(budget)] for r in frame]
            mode=sum(a["recall"] for a in q)/max(1,sum(a["target"] for a in q))
            energy=sum(a["recovered_modal_energy"] for a in q)/max(1.e-30,sum(a["total_modal_energy"] for a in q))
            rows+=[f"| {budget} | {mode:.2%} | {energy:.2%} | {sum(a['missed_coherent_energy'] for a in q):.6g} |"]
        rows+=["","[逐状态通信、相位及 Actor 对照](../../artifacts/scene_specific_action_evolution_v3/evaluation.json)",""]
    else:
        rows+=["冻结后的独立路线评价目前无完整回执。",""]
    history=out/"long/result.json"
    if history.exists():
        r=read(history)
        delta=np.asarray(r["delta_NMSE"])
        gap=np.asarray(r["gaps_ticks"])
        dense=delta[gap==1]
        y=np.asarray(r["raw_MRT"])
        z=np.asarray(r["deployed_MRT"])
        rows+=["1,080 步连续物理推进使用 "+str(len(r["steps"]))+" 个原生检查点，其中 "+str(r["fresh_solves"])+
            " 个为冻结预测后的新求解，共形成 "+str(len(dense))+" 对 10 ms 原生差分。终点 CSI NMSE 为 "+
            fmt(r["CSI_NMSE"][-1])+"，10 ms ΔH P95 为 "+fmt(np.quantile(dense,.95) if len(dense) else None)+
            "，检查点平均部署速率损失为 "+f"{1-z.mean()/y.mean():.2%}"+"。","",
            "[独立长轨迹回核](../../artifacts/scene_specific_action_evolution_v3/long/result.json)",""]
    for kind in ("continuous","branch"):
        timing=out/f"timing-{kind}.json"
        if not timing.exists():
            continue
        p=read(timing)
        rows+=["| 执行时钟 | 环境或分支数 | Median / P95 / P99 ms | 每秒环境步或分支 | 样本数 |",
               "|---|---:|---:|---:|---:|"]
        for row in p["rows"]:
            stat=row["statistics"]["wall_s"]
            value=" / ".join(fmt(1000*stat[q]) for q in ("median","p95","p99"))
            label="10 ms 连续" if kind=="continuous" else "0.4 s 完整分支"
            rows+=[f"| {label} | {row['size']} | {value} | {fmt(row['full_actions_per_second'])} | {row['reps']} |"]
        rows+=[""]
    for i in (1000,10000):
        p=out/f"stress-{i}.json"
        if p.exists():
            rows+=[f"[{i:,} 步压力测试回执](../../artifacts/scene_specific_action_evolution_v3/stress-{i}.json)",""]
    rows+=["## 平台验收判断","",
        "V3 保留 Full64 与零在线 RT。独立部分认证已经定位恢复场和二、三阶建筑—车辆贡献。正式验收还需同时达到动作差分、排序、部署通信与全环境延迟阈值。以本报告列出的已完成回执判定，当前平台未通过，未启动 World Action Model 开发。",""]
    path.write_text(text+"\n".join(rows))


if __name__=="__main__":
    report(OUT)
