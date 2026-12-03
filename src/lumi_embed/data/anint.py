"""Dados do treino anti-interferência (AnInter, EMNLP 2026), adaptado ao pipeline: positivos com ruído.

Para cada consulta, o documento original (a resposta) é emendado a k outras respostas, sem relação com a
consulta, em ordem aleatória. A consulta deve achar o original e todas as emendas que o contêm (perda
`multipos`, train/losses.py). Como no paper:
- respostas de 100 a 250 palavras, que o teacher já põe em 1º lugar com folga sobre o 2º candidato
  (min_gap): as outras respostas servem de ruído, e não de documentos relacionados;
- janela circular de k + 1 respostas sobre uma ordem embaralhada: cada resposta entra em k + 1 emendas por
  nível k. Com k ∈ {1..5}, são 20 emendas mais o original por consulta (etapa a); a etapa b usa k ∈ {6..10}.

Diferenças, para proteger a generalização (DECISIONS.md):
- pares que o modelo nunca viu vêm primeiro (o que não está em nenhum conjunto de treino ou dev);
- cada par passa pelo índice de contaminação atual (o corrigido, que a auditoria usou);
- ~30 % de exemplos curtos do S2 (replay, sem os acusados pela auditoria), com todas as tarefas.

Saídas: sets/anint/golds.jsonl (as respostas, na ordem do índice `gold`), sets/anint-<etapa>/train.jsonl
(exemplos com `gold` e `windows`, listas de índices de cada emenda, mais o replay) e sets/anint/info.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import statistics
from collections import Counter

from ..utils import EmbedError, data_dir, iter_jsonl, write_json
from .mix import _write, audit_hit_ids, component

log = logging.getLogger("lumi_embed.anint")

SKIP_SETS = ("anint", "needle")  # conjuntos derivados: não contam como "já visto"


def _h(s: str) -> float:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16) / 16**12


def seen_ids() -> set[str]:
    """Ids de todos os exemplos de treino e de dev já montados (o que algum checkpoint pode ter visto)."""
    ids: set[str] = set()
    root = data_dir("sets")
    for f in sorted(root.glob("*/*.jsonl")) if root.exists() else []:
        if f.parent.name.split("-")[0] in SKIP_SETS:
            continue
        for r in iter_jsonl(f):
            if r.get("id"):
                ids.add(str(r["id"]))
    return ids


def dev_ids() -> set[str]:
    """Ids dos exemplos de dev: nunca entram num treino. O seen_ids junta treino e dev, e os pares "já vistos"
    completam a seleção: nos dados do C4-anint e do C4-ctrl, o dev podia entrar assim (DECISIONS.md)."""
    root = data_dir("sets")
    return {str(r["id"]) for f in (sorted(root.glob("*/dev.jsonl")) if root.exists() else [])
            for r in iter_jsonl(f) if r.get("id")}


def gap(ex: dict) -> float:
    """Folga do teacher entre o positivo e o melhor outro candidato (o 1º negativo sem filtro)."""
    cands = [x.get("score") for x in (ex.get("naive_negatives") or ex.get("negatives") or []) if isinstance(x, dict)]
    cands = [c for c in cands if c is not None]
    return float(ex.get("pos_score", 0.0)) - (max(cands) if cands else 0.0)


def eligible(ex: dict, acfg: dict) -> bool:
    lo, hi = acfg.get("words", [100, 250])
    return (ex.get("task", "retrieval") == "retrieval" and component(ex) in acfg.get("components", [])
            and lo <= len(ex["positive"].split()) <= hi
            and int((ex.get("teacher") or {}).get("rank_pos", 1)) == 1 and gap(ex) >= float(acfg.get("min_gap", 0.15)))


def windows(n: int, levels: list[int], seed: int) -> list[list[list[int]]]:
    """Algoritmo 1 do paper: para cada nível k, janelas circulares de k + 1 posições sobre uma ordem
    embaralhada, com a ordem dentro da janela sorteada. Devolve, para cada índice, as janelas que o contêm."""
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    out: list[list[list[int]]] = [[] for _ in range(n)]
    for k in levels:
        if k + 1 > n:
            raise EmbedError(f"Nível k = {k} pede {k + 1} documentos por emenda, e só há {n}.")
        for t in range(n):
            w = [perm[(t + j) % n] for j in range(k + 1)]
            rng.shuffle(w)
            for g in w:
                out[g].append(w)
    return out


def select_pairs(candidates, acfg: dict, seen: set[str], contaminated) -> tuple[list[dict], dict]:
    """Os n_queries pares: inéditos primeiro, depois os já vistos (cada grupo por hash), sem contaminação,
    sem acusados pela auditoria e sem resposta repetida."""
    n = int(acfg.get("n_queries", 4000))
    flagged = audit_hit_ids()
    pool = sorted(candidates, key=lambda e: (str(e["id"]) in seen, _h(str(e["id"]))))
    out, texts, stats = [], set(), Counter()
    for ex in pool:
        if len(out) >= n:
            break
        if str(ex["id"]) in flagged or ex["positive"] in texts:
            stats["skipped_audit_or_duplicate"] += 1
            continue
        texts_ex = [ex["query"], ex["positive"]] + [x["text"] if isinstance(x, dict) else x
                                                     for x in ex.get("negatives") or []]
        if any(contaminated(t) for t in texts_ex):
            stats["skipped_contaminated"] += 1
            continue
        texts.add(ex["positive"])
        stats["seen" if str(ex["id"]) in seen else "fresh"] += 1
        out.append(ex)
    if len(out) < n:
        log.warning("Só %d pares elegíveis para o AnInter (pedidos: %d)", len(out), n)
    return out, dict(stats)


def build_anint(candidates, s2_train: list[dict], acfg: dict, seen: set[str], contaminated,
                seed: int) -> tuple[list[str], dict[str, list[dict]], dict]:
    pairs, stats = select_pairs(candidates, acfg, seen, contaminated)
    if len(pairs) < 2:
        raise EmbedError("Pares insuficientes para o AnInter: confira os filtros (anint em data.yaml).")
    golds = [ex["positive"] for ex in pairs]
    k_neg = int(acfg.get("negatives", 4))
    flagged = audit_hit_ids()
    frac = float(acfg.get("replay_s2", 0.0))
    cand = [r for r in s2_train if str(r.get("id")) not in flagged]
    n_rep = min(len(cand), int(round(len(pairs) * frac / (1 - frac)))) if frac > 0 else 0
    replay = random.Random(seed + 31).sample(cand, n_rep)
    sets, info = {}, {"pairs": len(pairs), "selection": stats, "replay_s2": n_rep,
                      "components": dict(Counter(component(ex) for ex in pairs)),
                      "gap_median": round(statistics.median(gap(ex) for ex in pairs), 4),
                      "gold_words_median": statistics.median(len(g.split()) for g in golds), "stages": {}}
    for i, (stage, levels) in enumerate(sorted((acfg.get("stages") or {}).items())):
        wins = windows(len(golds), [int(k) for k in levels], seed + 101 * (i + 1))
        rows = []
        for g, ex in enumerate(pairs):
            row = {"id": f"anint-{ex['id']}", "task": "retrieval", "query": ex["query"], "positive": ex["positive"],
                   "gold": g, "windows": wins[g], "negatives": (ex.get("negatives") or [])[:k_neg],
                   "source": {"of": ex["id"], "component": component(ex), "fresh": str(ex["id"]) not in seen,
                              "gap": round(gap(ex), 4)}}
            if ex.get("instruction"):
                row["instruction"] = ex["instruction"]
            rows.append(row)
        rows += replay
        random.Random(seed + 7 * (i + 1)).shuffle(rows)
        sets[stage] = rows
        words = [sum(len(golds[j].split()) for j in w) for g in range(len(golds)) for w in wins[g]]
        info["stages"][stage] = {"levels": [int(k) for k in levels], "rows": len(rows),
                                 "windows_per_query": len(wins[0]), "window_words_median": statistics.median(words),
                                 "window_words_max": max(words)}
    return golds, sets, info


def run_anint(cfg: dict) -> dict:
    from .decontaminate import Hasher, build_index, is_contaminated

    acfg = cfg["anint"]
    seed = int(cfg.get("seed", 1234))
    s2 = data_dir("sets", "S2", "train.jsonl")
    if not s2.exists():
        raise EmbedError(f"{s2} não existe: rode o mix antes.")
    seen, held = seen_ids(), dev_ids()
    inputs = [data_dir(f) for f in acfg.get("inputs", ["mined/retrieval.jsonl"])]
    candidates = []
    for p in inputs:
        if not p.exists():
            raise EmbedError(f"Entrada ausente: {p}")
        candidates += [{k: ex.get(k) for k in ("id", "task", "query", "positive", "instruction", "negatives",
                                               "naive_negatives", "pos_score", "teacher", "source", "lang")}
                       for ex in iter_jsonl(p) if eligible(ex, acfg) and str(ex["id"]) not in held]
    log.info("AnInter: %d pares elegíveis (%d já vistos)", len(candidates),
             sum(str(e["id"]) in seen for e in candidates))
    dcfg = cfg["decontamination"]
    index, hasher = build_index(cfg), Hasher()
    n, thr = int(dcfg["ngram"]), float(dcfg["threshold"])
    golds, sets, info = build_anint(candidates, list(iter_jsonl(s2)), acfg, seen,
                                    lambda t: bool(is_contaminated(hasher, t, index, n, thr)), seed)
    out = data_dir("sets", "anint", "golds.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for i, t in enumerate(golds):
            fh.write(json.dumps({"gold": i, "text": t}, ensure_ascii=False) + "\n")
    for stage, rows in sets.items():
        _write(stage, "train", rows)
    info.update(eligible=len(candidates), index_tasks=len(index["meta"]["tasks"]))
    write_json(data_dir("sets", "anint", "info.json"), info)
    log.info("AnInter: %s", info)
    return info
