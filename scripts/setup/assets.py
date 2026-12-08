#!/usr/bin/env python3
"""Pack, verify and restore versioned WiWo-MA asset profiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {"core": 0, "research": 1, "full": 2}
SOURCE = "assets/_authorized_town02_source"
CORE = (
    "artifacts/neural_sim_v3/town-assets/",
    "artifacts/neural_wireless_environment_v3/dataset/",
    "artifacts/neural_wireless_environment_v3/model-mesh/",
    "artifacts/neural_wireless_environment_v3/actor-bvh.npz",
    "artifacts/neural_wireless_environment_v4/actor-",
    "artifacts/neural_wireless_environment_v4/static-bvh.",
    "artifacts/neural_wireless_environment_v4/fit/",
    "artifacts/scene_specific_action_evolution_v2/face-bank.json",
    "artifacts/scene_specific_action_evolution_v3/face-bank.json",
    "artifacts/scene_specific_action_evolution_v3/mixed-bank.",
    "artifacts/scene_specific_action_evolution_v3/fit/",
)
SECRETS = {".env", ".netrc", ".git-credentials", "credentials.json"}
CACHES = {"cache", "__pycache__", ".pytest_cache", ".ruff_cache"}
BULK = ("artifacts/neural_sim_v3/production-01/corpus-504/",
        "artifacts/neural_sim_v3/production-01/dynamic-144/")


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name != path.as_posix() or not path.parts:
        raise ValueError(f"Invalid asset path: {name}")
    if path.parts[0] not in ("assets", "artifacts", "data"):
        raise ValueError(f"Path outside asset directories: {name}")
    return path


def classify(name):
    p = PurePosixPath(name)
    if p.name in SECRETS or p.suffix in {".pem", ".key", ".pid", ".lock", ".pyc"} or set(p.parts)&CACHES:
        return None
    if name.startswith(("assets/town02/", SOURCE + "/", *CORE)):
        return "core"
    if name.startswith(BULK):
        return "history-corpus504" if "/corpus-504/" in name else "history-dynamic144"
    if name.startswith(("artifacts/neural_", "artifacts/scene_specific_action_evolution_", "data/")):
        return "research"
    return "history-other"


def entries(root, source):
    for folder, prefix in [(root/"assets/town02","assets/town02"),(root/"artifacts","artifacts"),
                           (root/"data","data"),(source,SOURCE)]:
        if folder is None or not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"Review asset symlink: {p}")
            if p.is_file():
                yield p, prefix+"/"+p.relative_to(folder).as_posix()


def write_json(path, payload):
    tmp=path.with_name("."+path.name+".partial")
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def create(args):
    bundle=args.bundle
    bundle.mkdir(parents=True,exist_ok=True,mode=0o700)
    groups={}
    excluded={}
    inventory={}
    for p,name in entries(ROOT,args.town02_source):
        group=classify(name)
        if group is None:
            excluded[name]=p.stat().st_size
            continue
        groups.setdefault(group,[]).append((p,name))
    for group, files in groups.items():
        receipt=bundle/(group+".json")
        archive=bundle/(group+".tar.zst")
        if receipt.exists():
            recorded=json.loads(receipt.read_text())
            if recorded["archive_sha256"] != hash_file(archive):
                raise ValueError(f"Damaged existing archive: {archive}")
            source={name:p for p,name in files}
            if set(source)!= {r["path"] for r in recorded["files"]}:
                raise ValueError(f"Source inventory changed for {group}")
            for r in recorded["files"]:
                if hash_file(source[r["path"]])!=r["sha256"]:
                    raise ValueError(f"Source asset changed after freeze: {r['path']}")
            inventory[group]=recorded
            continue
        output=archive.with_suffix(".zst.partial")
        records=[]
        with output.open("wb") as compressed:
            with subprocess.Popen(["zstd","-T4","-3","-q","-c"],stdin=subprocess.PIPE,stdout=compressed) as process:
                with tarfile.open(mode="w|",fileobj=process.stdin) as pack:
                    for p,name in files:
                        info=pack.gettarinfo(p,arcname=name)
                        info.uid=info.gid=0
                        info.uname=info.gname=""
                        with p.open("rb") as stream:
                            witness=HashReader(stream)
                            pack.addfile(info,witness)
                        records.append(dict(path=name,bytes=info.size,sha256=witness.digest.hexdigest()))
                process.stdin.close()
                if process.wait():
                    raise RuntimeError(f"zstd failed for {group}")
        output.replace(archive)
        inventory[group]=dict(archive=archive.name,archive_sha256=hash_file(archive),
            archive_bytes=archive.stat().st_size,unpacked_bytes=sum(r["bytes"] for r in records),
            profile=group if group in ("core","research") else "full",files=records)
        write_json(receipt,inventory[group])
        print(group,len(records),archive.stat().st_size,flush=True)
    write_json(bundle/"archive-index.json",dict(schema=1,access="authorized private transfer",volumes=inventory,excluded=excluded))


class HashReader:
    def __init__(self, stream):
        self.stream=stream
        self.digest=hashlib.sha256()

    def read(self, size):
        data=self.stream.read(size)
        self.digest.update(data)
        return data


def selected(args):
    index=json.loads((args.index or args.bundle/"archive-index.json").read_text())
    if index["schema"]!=1:
        raise ValueError("Unsupported manifest version")
    return [v for v in index["volumes"].values() if PROFILES[v["profile"]]<=PROFILES[args.profile]]


def destination(root,name):
    path=root.joinpath(*safe(name).parts)
    for item in (path,*path.parents):
        if item==root:
            break
        if item.is_symlink():
            raise ValueError(f"Refusing to restore through symlink: {item}")
    return path


def good(path, record):
    return path.is_file() and path.stat().st_size==record["bytes"] and hash_file(path)==record["sha256"]


def restore(args):
    root=args.root.resolve()
    for volume in selected(args):
        records={r["path"]:r for r in volume["files"]}
        conflicts=[r["path"] for r in records.values()
                   if (p:=destination(root,r["path"])).exists() and not good(p,r)]
        if conflicts and not args.repair:
            raise ValueError(f"Existing assets differ: {conflicts[:8]}. Use --repair to retain them before restoration.")
        if len(records)==sum(destination(root,p).is_file() for p in records) and not conflicts:
            print("verified existing",volume["archive"],len(records))
            continue
        archive=args.bundle/volume["archive"]
        if hash_file(archive)!=volume["archive_sha256"]:
            raise ValueError(f"Archive integrity failure: {archive}")
        with subprocess.Popen(["zstd","-dc","--",archive],stdout=subprocess.PIPE) as process:
            with tarfile.open(mode="r|",fileobj=process.stdout) as pack:
                seen=set()
                for entry in pack:
                    name=entry.name
                    p=destination(root,name)
                    if name in seen or name not in records or not entry.isfile() or entry.size!=records[name]["bytes"]:
                        raise ValueError(f"Unexpected tar member {name}")
                    seen.add(name)
                    if p.exists() and name not in conflicts:
                        continue
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as tmp:
                        temporary=Path(tmp.name)
                        try:
                            shutil.copyfileobj(pack.extractfile(entry),tmp)
                            tmp.flush()
                            if not good(temporary,records[name]):
                                raise ValueError(f"Restored hash mismatch: {name}")
                            if p.exists():
                                backup=p.with_name(p.name+".before-repair-"+hash_file(p))
                                if not backup.exists():
                                    os.link(p,backup)
                                temporary.replace(p)
                            else:
                                os.link(temporary,p)
                        finally:
                            temporary.unlink(missing_ok=True)
                if seen!=records.keys():
                    raise ValueError("Archive is incomplete")
            if process.wait():
                raise RuntimeError("Archive decoder failed")
        print("restored",volume["archive"],len(records))


def verify(args):
    for v in selected(args):
        if args.volumes and hash_file(args.bundle/v["archive"])!=v["archive_sha256"]:
            raise ValueError(f"Archive hash differs: {v['archive']}")
        files=v["files"]
        failures=[r["path"] for r in files if not good(destination(args.root.resolve(),r["path"]),r)]
        if failures:
            raise ValueError(f"{v['archive']}: {len(failures)} missing or changed, first {failures[:8]}")
        print("verified",v["archive"],len(files))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="operation",required=True)
    p=sub.add_parser("pack")
    p.add_argument("bundle",type=Path)
    p.add_argument("--town02-source",type=Path)
    for job in ("restore","verify"):
        p=sub.add_parser(job)
        p.add_argument("bundle",type=Path)
        p.add_argument("--root",type=Path,default=ROOT)
        p.add_argument("--profile",choices=PROFILES,default="full")
        p.add_argument("--index",type=Path,help="Alternate trusted volume index")
        p.add_argument("--repair",action="store_true")
        p.add_argument("--volumes",action="store_true")
    a=parser.parse_args()
    {"pack":create,"restore":restore,"verify":verify}[a.operation](a)


if __name__=="__main__":
    main()
