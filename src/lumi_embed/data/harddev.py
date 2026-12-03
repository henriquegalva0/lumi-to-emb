"""Dev curto difícil em PT-BR (sets/hard/dev.jsonl): achar o documento certo entre vários parecidos.

No retrieval do dev curto, o C3-long fica perto do teto (0,978): cada consulta concorre com documentos quase
sempre de outro assunto. Por isso ele quase não viu a perda do AnInter (−1,7 ponto, contra −6,8 no retrieval do
MTEB-BR), que se concentra em coleções de textos do mesmo domínio (JurisTCU, Quati). Aqui:

- consultas: pares minerados que não entraram em nenhum treino (nem no do AnInter), em que o teacher põe o
  positivo em 1º lugar, mas com pouca folga (max_gap) sobre o 2º candidato. Quem mede a dificuldade é o teacher,
  e não um dos modelos comparados;
- concorrentes: os vizinhos que o teacher achou para todas as consultas da mesma origem (até 16 por consulta).
  Alguns podem responder à consulta também: o ruído é o mesmo para todos os modelos.

Uma tarefa por origem (hard_wiki, hard_synth, hard_mmarco), com documentos de até 512 tokens, como no MTEB-BR.
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict

from ..utils import EmbedError, data_dir, iter_jsonl, write_json
from .anint import _h, gap
from .mix import _write, component

log = logging.getLogger("lumi_embed.harddev")

TASKS = {"natural": "hard_wiki", "synth_retrieval": "hard_synth", "mmarco": "hard_mmarco"}


def trained_ids() -> set[str]:
    """Ids de todos os exemplos de treino; nos do AnInter, o id do par de origem."""
    ids: set[str] = set()
    for f in sorted(data_dir("sets").glob("*/train.jsonl")):
        for r in iter_jsonl(f):
            src = r.get("source")
            ids.add(str((src.get("of") if isinstance(src, dict) else None) or r.get("id")))
    return ids


def build_hard_dev(mined, used: set[str], golds: set[str], contaminated, n: int, max_gap: float) -> list[dict]:
    pools: dict[str, list[dict]] = defaultdict(list)
    for ex in mined:
        comp = component(ex)
        if ex.get("task") != "retrieval" or comp not in TASKS or str(ex["id"]) in used or ex["positive"] in golds:
            continue
        if int((ex.get("teacher") or {}).get("rank_pos", 0)) == 1 and gap(ex) <= max_gap:
            pools[comp].append(ex)
    rows = []
    for comp, task in TASKS.items():
        got, positives = 0, set()
        for ex in sorted(pools[comp], key=lambda e: _h(str(e["id"]))):
            if got >= n:
                break
            near = (ex.get("naive_negatives") or []) + (ex.get("negatives") or [])
            negs = list(dict.fromkeys(x["text"] for x in near if x["text"] != ex["positive"]))
            if ex["positive"] in positives or not negs or any(contaminated(t) for t in [ex["query"], ex["positive"], *negs]):
                continue
            positives.add(ex["positive"])
            row = {"id": str(ex["id"]), "task": task, "query": ex["query"], "positive": ex["positive"],
                   "negatives": [{"text": t, "score": None} for t in negs],
                   "source": {"component": comp, "gap": round(gap(ex), 4)}}
            if ex.get("instruction"):
                row["instruction"] = ex["instruction"]
            rows.append(row)
            got += 1
        log.info("%s: %d consultas (%d possíveis)", task, got, len(pools[comp]))
    return rows


def anint_overlap() -> dict[str, int]:
    """Consultas dos devs que entraram no treino do AnInter: a seleção dos pares dele não excluía os devs."""
    f = data_dir("sets", "anint-a", "train.jsonl")
    if not f.exists():
        return {}
    pairs = {str(r["source"]["of"]) for r in iter_jsonl(f) if "gold" in r}
    out = {"pares_do_aninter": len(pairs)}
    for name, key in (("S2", lambda r: r.get("id")), ("needle", lambda r: r["source"]["needle_of"])):
        dev = data_dir("sets", name, "dev.jsonl")
        if dev.exists():
            ids = {str(key(r)) for r in iter_jsonl(dev)}
            out[f"{name}/dev"], out[f"{name}/dev no AnInter"] = len(ids), len(ids & pairs)
    return out


def run_hard_dev(cfg: dict) -> dict:
    from .decontaminate import Hasher, build_index, is_contaminated

    hcfg, dcfg = cfg["hard"], cfg["decontamination"]
    mined = data_dir("mined", "retrieval.jsonl")
    if not mined.exists():
        raise EmbedError(f"{mined} não existe: rode o mine antes.")
    gold_file = data_dir("sets", "anint", "golds.jsonl")
    golds = {r["text"] for r in iter_jsonl(gold_file)} if gold_file.exists() else set()
    index, hasher = build_index(cfg), Hasher()
    ng, thr = int(dcfg["ngram"]), float(dcfg["threshold"])
    rows = build_hard_dev(iter_jsonl(mined), trained_ids(), golds,
                          lambda t: bool(is_contaminated(hasher, t, index, ng, thr)),
                          int(hcfg["n_per_component"]), float(hcfg["max_gap"]))
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    few = {t: len(by_task[t]) for t in TASKS.values() if len(by_task[t]) < int(hcfg["min_per_component"])}
    if few:
        raise EmbedError(f"Poucas consultas para o dev difícil: {few}. Aumente hard.max_gap em data.yaml.")
    _write("hard", "dev", rows)
    info = {"rows": {t: len(v) for t, v in by_task.items()},
            "gap_median": {t: round(statistics.median(r["source"]["gap"] for r in v), 4) for t, v in by_task.items()},
            "negatives_median": {t: statistics.median(len(r["negatives"]) for r in v) for t, v in by_task.items()},
            "anint_overlap": anint_overlap()}
    write_json(data_dir("sets", "hard", "info.json"), info)
    log.info("Dev difícil: %s", info)
    return info
