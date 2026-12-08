"""Generate public-safe metadata from private research assets."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(file,data):
    (ROOT/"manifests"/file).write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")


def opened(file):
    try:
        return json.loads(file.read_text())
    except (OSError,ValueError):
        return {}


def name(path):
    return path.relative_to(ROOT).as_posix()


def catalog():
    metadata=[]
    by_group={}
    for p in sorted(ART.rglob("*")):
        if not p.is_file():
            continue
        group=p.relative_to(ART).parts[0]
        row=by_group.setdefault(group,dict(bytes=0,files=0))
        row["bytes"]+=p.stat().st_size
        row["files"]+=1
        if p.suffix not in {".pt",".pth",".ckpt"}:
            continue
        family=p.relative_to(ART).parts[0]
        parent=p.parent
        freeze=opened(parent/"frozen.json")
        named=freeze.get("models",{}).get(p.stem,{})
        info=opened(p.with_suffix(".json")) or named or opened(parent/"fit.json")
        if family.startswith("scene_specific_action_evolution"):
            release=family[-1]
            entry=f"scripts/setup/wiwo reproduce ssnaes-v{release}"
            report=sorted((ROOT/"docs"/family).glob("*.md"))
        elif family.startswith("neural_wireless_environment"):
            entry="scripts/setup/wiwo smoke" if family.endswith("3") else "docs/neural-operators.md"
            report=sorted((ROOT/"docs"/family).glob("*.md"))
        else:
            entry="docs/neural-operators.md"
            report=[]
        record=dict(path=name(p),family=family,sha256=sha(p),bytes=p.stat().st_size,
            architecture=info.get("arch",info.get("kind")),
            parameters=info.get("parameters",info.get("parameter_count")),
            seed=info.get("seed",freeze.get("seed")),
            training_ids=info.get("training",freeze.get("train")),
            associated_configuration=[name(parent/f) for f in ("frozen.json","fit.json","manifest.json") if (parent/f).exists()],
            recorded_in_frozen_receipt=bool(named or p.stem=="frozen"),
            scene="Town02 Full64" if family.startswith(("scene_specific_","neural_wireless_")) else None,
            output_shape=[40,64,64] if family.startswith(("scene_specific_","neural_wireless_")) else None,
            input_output_contract="See version index and original training receipt",
            propagation_assets="Restored at original project-relative paths. See version index for shared dependencies.",
            training_runtime="See its original experiment receipt. Migration smoke pairs Torch 2.11.0+cu126.",
            reports=[name(q) for q in report],entry=entry,release_visibility="authorized private archive",
            recommended_use="Frozen research comparison or development diagnostic")
        metadata.append(record)
    dump("models.json",dict(schema=1,missing_fields="Null when the adjacent receipt did not specify a value.",models=metadata))
    volumes={
        "core":"Town02 import and source, current deterministic BVHs, tables and frozen fields",
        "research":"Operator families, trained checkpoints and research datasets except the two bulk historical groups",
        "history-corpus504":"Corpus-504 preserved at its original directory",
        "history-dynamic144":"Dynamic-144 preserved at its original directory",
        "history-other":"Remaining original technical records, visualizations and historical outputs",
    }
    dump("artifacts.json",dict(schema=1,archive="Private volumes with archive-index.json and per-file SHA-256",
        visibility="All raw artifacts, weights, assets and archived logs are transferred privately",
        volumes=volumes,directory_totals={k:v for k,v in sorted(by_group.items()) if k.startswith(("neural_","scene_specific_"))}))
    dump("datasets.json",dict(schema=1,reference_handling="Preserve original bytes, scope and trajectory splits. Keep sealed routes out of model selection.",
        datasets=[
        {"name":"Corpus-504","path":"artifacts/neural_sim_v3/production-01/corpus-504","profile":"full"},
        {"name":"Dynamic-144","path":"artifacts/neural_sim_v3/production-01/dynamic-144","profile":"full"},
        *[{"name":f"DC-NWFS V{i}","path":f"artifacts/neural_wireless_environment_v{i}","profile":"research"} for i in range(1,5)],
        *[{"name":f"SS-NAES V{i}","path":f"artifacts/scene_specific_action_evolution_v{i}","profile":"research"} for i in range(1,4)],
        {"name":"Original plus imported Town02","path":"assets/town02","profile":"core","public":False},
    ]))


if __name__=="__main__":
    catalog()
