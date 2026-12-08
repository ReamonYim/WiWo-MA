"""Materialize portable runtime copies while preserving frozen source SHA-256."""
from pathlib import Path
import os
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT/"scripts/research"
OVERLAY = ROOT/"scripts/.wiwo-research"
OLD_ROOT = "/"+"root/project/"+"WiWo-MA"
OLD_TORCH = "/"+"root/anaconda3/envs/"+"pointnet_gpu/bin/python"


def path(value):
    value = os.fspath(value)
    if value == OLD_ROOT or value.startswith(OLD_ROOT+"/"):
        return ROOT/value[len(OLD_ROOT):].lstrip("/")
    return Path(value)


def prepare():
    OVERLAY.mkdir(exist_ok=True)
    for p in sorted(ORIGINAL.iterdir()):
        if p.suffix not in (".py",".sh") or not p.is_file():
            continue
        raw=p.read_text()
        new=raw
        if p.suffix==".py":
            new=new.replace('"'+OLD_TORCH+'"','__import__("os").environ["WIWO_TORCH_PYTHON"]')
            new=new.replace("'"+OLD_TORCH+"'",'__import__("os").environ["WIWO_TORCH_PYTHON"]')
            # These immutable archive fields are paths, rather than configuration payloads.
            mapping=r'Path\(([^\n]+?\["(?:directory|source_path)"\])\)'
            new=re.sub(mapping,r'__import__("wiwo_portable").path(\1)',new)
        else:
            new=new.replace("scripts/research/","scripts/.wiwo-research/")
            new=new.replace('"'+OLD_TORCH+'"','"$WIWO_TORCH_PYTHON"').replace(OLD_TORCH,'"$WIWO_TORCH_PYTHON"')
            new=new.replace('"$PWD/.venv-full/bin/python"','"$WIWO_RT_PYTHON"')
            new=re.sub(r'=\.venv-full/bin/python(?=\n)', '="$WIWO_RT_PYTHON"', new)
            new=new.replace(".venv-full/bin/pytest",' "$WIWO_RT_PYTHON" -m pytest')
        target=OVERLAY/p.name
        if target.exists() and target.read_text()==new:
            continue
        with tempfile.NamedTemporaryFile(mode="w",dir=OVERLAY,delete=False) as f:
            f.write(new)
        temp=Path(f.name)
        temp.chmod(p.stat().st_mode&0o777)
        temp.replace(target)
    (OVERLAY/"wiwo_portable.py").write_text(Path(__file__).read_text())
    return OVERLAY


if __name__=="__main__":
    print(prepare())
