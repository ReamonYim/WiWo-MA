#!/usr/bin/env python3
"""Check local Markdown links against the checkout and the private archive index."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def archived_paths() -> set[str]:
    path = ROOT / 'manifests/research-doc-links.json'
    entries = json.loads(path.read_text())['archive_paths'] if path.exists() else {}
    for name, info in entries.items():
        if (
            not name.startswith('artifacts/')
            or Path(name).as_posix() != name
            or '..' in Path(name).parts
            or not info['volume']
            or not re.fullmatch(r'[a-f0-9]{64}', info['sha256'])
        ):
            raise ValueError(f'Invalid archived documentation target {name}')
    return set(entries)


def main() -> None:
    archived = archived_paths()
    errors = []
    checked = private = 0
    for page in [ROOT / 'README.md', *sorted((ROOT / 'docs').rglob('*.md'))]:
        text = re.sub(r'```.*?```', '', page.read_text(), flags=re.S)
        for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)', text):
            destination = match[1].strip().split(' ', 1)[0].strip('<>')
            if not destination or destination.startswith(('#', 'http://', 'https://', 'mailto:')):
                continue
            checked += 1
            target = (page.parent / destination.split('#')[0]).resolve()
            if target.is_relative_to(ROOT):
                if target.exists():
                    continue
                if target.relative_to(ROOT).as_posix() in archived:
                    private += 1
                    continue
            errors.append(f'{page.relative_to(ROOT)}: {destination}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Passed {checked} local documentation links ({private} verified against archive index)')


if __name__ == '__main__':
    main()
