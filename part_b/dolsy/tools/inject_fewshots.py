"""Copy data/fewshots_build.yaml into the few_shots of each prompt at a given version.

  python tools/inject_fewshots.py 1.0.0
Only use this on a version you have not run evaluations with yet. Once runs exist, add a NEW version instead
(copy 1.0.0.yaml to 1.1.0.yaml, bump version, add a changelog line, then inject into 1.1.0).
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
version = sys.argv[1]
blocks = yaml.safe_load((ROOT / "data" / "fewshots_build.yaml").read_text(encoding="utf-8"))
for pid, shots in blocks.items():
    f = ROOT / "registry" / "prompts" / pid / f"{version}.yaml"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("few_shots:"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() and not lines[i].startswith((" ", "-")))
    dumped = yaml.safe_dump({"few_shots": shots}, allow_unicode=True, sort_keys=False, width=120)
    lines[start:end] = [dumped, "\n"]
    f.write_text("".join(lines), encoding="utf-8")
    print(f"{pid} {version}: {len(shots)} few-shots")
