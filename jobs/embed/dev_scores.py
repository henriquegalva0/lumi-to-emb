#!/usr/bin/env python3
"""Notas de checkpoints num dev avaliado pelo comando `dev` (results/embed/dev/<TAG>/<ckpt>.json).

Uma coluna por tarefa (no dev de agulha: needle_2k, needle_4k, needle_8k): nDCG@10 e, abaixo, R@10.
Só biblioteca padrão: roda na sessão de login.
Uso (na raiz do clone):  python3 jobs/embed/dev_scores.py [TAG=needle]
"""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
tag = sys.argv[1] if len(sys.argv) > 1 else "needle"
d = root / "results" / "embed" / "dev" / tag
files = sorted(d.glob("*.json")) if d.exists() else []
if not files:
    sys.exit(f"Sem resultados em {d}")
res = {f.stem: json.loads(f.read_text()) for f in files}
tasks = sorted({t for r in res.values() for t in r.get("tasks", {})})
first = next(iter(res.values()))["tasks"]
print(f"dev {tag}: " + ", ".join(f"{t} (n={first[t]['n']}, pool={first[t]['pool']})" for t in tasks if t in first))
w = max([len("checkpoint")] + [len(c) for c in res])
cw = [max(len(t), 7) for t in tasks]
for metric in ("ndcg@10", "recall@10"):
    print(f"\n{metric}")
    print(f"   {'checkpoint':{w}s}  " + "  ".join(f"{t:>{c}s}" for t, c in zip(tasks, cw)) + "    média")
    for ck, r in res.items():
        vals = [r["tasks"].get(t, {}).get(metric) for t in tasks]
        got = [v for v in vals if v is not None]
        cells = "  ".join(f"{v:>{n}.4f}" if v is not None else f"{'—':>{n}s}" for v, n in zip(vals, cw))
        print(f"   {ck:{w}s}  {cells}   {sum(got) / len(got):.4f}" if got else f"   {ck:{w}s}  {cells}")
