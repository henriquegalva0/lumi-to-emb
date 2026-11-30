"""Dev de agulha em PT-BR (sets/needle/dev.jsonl): achar um trecho curto escondido num documento longo.

O dev longo (retrieval_long) não separa modelos que diferem no Needle do LongEmbed: no M-L, o C3-long e o
merge ficaram em 0,9734 e 0,9733, com R@10 de 0,993. Cada consulta concorre com documentos longos de
assuntos diferentes, e o assunto basta para achar o certo. Aqui, como no Needle do LongEmbed, os
concorrentes dividem o mesmo fundo e só a agulha muda:

- agulha: o positivo de uma consulta de retrieval em português do dev curto (S2/dev), inserido numa
  fronteira de frase, a uma profundidade sorteada (a mesma nos três comprimentos);
- fundo: documentos do dev longo (long/dev) emendados até 8k tokens e cortados em 2k, 4k e 8k;
- concorrentes: os documentos do mesmo comprimento com as outras agulhas (n_needles / n_backgrounds por
  fundo) e os fundos sem agulha, como negativos.

Nada é gerado e nada vem do treino: agulhas e fundos saem só do dev. Uma tarefa por comprimento
(needle_2k, needle_4k, needle_8k), codificada com até 8k tokens (eval/dev.py, is_long_task).
"""

from __future__ import annotations

import hashlib
import logging
import re
import statistics
from collections import Counter

from ..utils import EmbedError, data_dir, iter_jsonl, write_json
from .mix import _write, component

log = logging.getLogger("lumi_embed.needle")

PREFIX = "needle_"  # o mesmo NEEDLE_PREFIX de eval/dev.py (este módulo não importa o torch)
LENGTHS = {f"{PREFIX}2k": 2048, f"{PREFIX}4k": 4096, f"{PREFIX}8k": 8192}
NEEDLE_COMPONENTS = ("natural", "synth_retrieval", "mmarco")  # retrieval em português
NEEDLE_WORDS = (40, 300)
MARGIN = 8  # folga para o </s> e para a diferença entre decodificar e codificar de novo
SEP = "\n\n"
_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")


def _h(s: str) -> float:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16) / 16**12


def _n_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def _breaks(text: str) -> list[int]:
    """Posições logo depois de um fim de frase ou de parágrafo, onde a agulha pode entrar."""
    return [m.end() for m in _BREAK.finditer(text) if m.end() < len(text)]


def _cut(tok, ids: list[int], n: int) -> str:
    """Começo do fundo com no máximo n tokens, terminado num fim de frase se houver um no último terço."""
    text = tok.decode(ids[:n])
    ends = [e for e in _breaks(text) if e >= 2 * len(text) // 3]
    return (text[: ends[-1]] if ends else text).rstrip()


def needle_rows(s2_dev: list[dict], n: int) -> list[dict]:
    """Consultas de retrieval em português com positivo de 40 a 300 palavras, sorteadas por hash."""
    seen, cand = set(), []
    for r in s2_dev:
        if r.get("task", "retrieval") != "retrieval" or component(r) not in NEEDLE_COMPONENTS:
            continue
        if not NEEDLE_WORDS[0] <= len(r["positive"].split()) <= NEEDLE_WORDS[1] or r["positive"] in seen:
            continue
        seen.add(r["positive"])
        cand.append(r)
    if len(cand) < n:
        raise EmbedError(f"O dev curto tem só {len(cand)} agulhas possíveis (pedidas: {n}).")
    return sorted(cand, key=lambda r: _h(str(r.get("id") or r["query"])))[:n]


def backgrounds(tok, long_dev: list[dict], n: int, max_len: int) -> list[list[int]]:
    """n fundos com pelo menos max_len tokens, cada um com documentos do dev longo emendados (sem repetir)."""
    docs = sorted({r["positive"] for r in long_dev}, key=_h)
    out, i = [], 0
    for _ in range(n):
        parts: list[str] = []
        ids: list[int] = []
        while len(ids) < max_len:
            if i >= len(docs):
                raise EmbedError(f"O dev longo tem só {len(docs)} documentos: não bastam para {n} fundos de "
                                 f"{max_len} tokens.")
            parts.append(docs[i])
            i += 1
            ids = tok.encode(SEP.join(parts), add_special_tokens=False)
        out.append(ids)
    return out


def insert(tok, bg_ids: list[int], needle: str, length: int, depth: float) -> tuple[str, float]:
    """Documento de até length − MARGIN tokens: o começo do fundo com a agulha numa fronteira de frase perto
    de depth (0 = início, 1 = fim). Devolve o texto e a profundidade real (posição relativa no fundo)."""
    budget = length - MARGIN - _n_tokens(tok, needle) - 2 * _n_tokens(tok, SEP)
    for _ in range(5):
        bg = _cut(tok, bg_ids, budget)
        at = min([0] + _breaks(bg) + [len(bg)], key=lambda p: abs(p - depth * len(bg)))
        head, tail = bg[:at].rstrip(), bg[at:].lstrip()
        doc = SEP.join(x for x in (head, needle, tail) if x)
        over = _n_tokens(tok, doc) - (length - MARGIN)
        if over <= 0:
            return doc, round(at / max(1, len(bg)), 3)
        budget -= over + 8
    raise EmbedError(f"Não coube uma agulha de {_n_tokens(tok, needle)} tokens em {length} tokens.")


def build_needle_dev(tok, s2_dev: list[dict], long_dev: list[dict], n_needles: int = 300,
                     n_backgrounds: int = 10) -> list[dict]:
    needles = needle_rows(s2_dev, n_needles)
    bgs = backgrounds(tok, long_dev, n_backgrounds, max(LENGTHS.values()))
    rows = []
    for task, length in LENGTHS.items():
        bare = [_cut(tok, ids, length - MARGIN) for ids in bgs]
        for k, r in enumerate(needles):
            nid = str(r.get("id") or f"q{_h(r['query']):.12f}")
            j = k % n_backgrounds
            doc, depth = insert(tok, bgs[j], r["positive"], length, _h(f"{nid}:depth"))
            row = {"id": f"{task}-{nid}", "task": task, "query": r["query"], "positive": doc,
                   "negatives": [{"text": bare[j], "score": None, "kind": "fundo sem agulha"}],
                   "source": {"needle_of": nid, "component": component(r), "background": j, "depth": depth,
                              "length": length}}
            if r.get("instruction"):
                row["instruction"] = r["instruction"]
            rows.append(row)
    return rows


def run_needle_dev(cfg: dict) -> dict:
    from transformers import AutoTokenizer

    ncfg = cfg.get("needle") or {}
    paths = [data_dir("sets", "S2", "dev.jsonl"), data_dir("sets", "long", "dev.jsonl")]
    for p in paths:
        if not p.exists():
            raise EmbedError(f"{p} não existe: rode o mix antes.")
    tok = AutoTokenizer.from_pretrained(cfg["model"]["hf_id"], revision=cfg["model"].get("revision"))
    s2, long_dev = list(iter_jsonl(paths[0])), list(iter_jsonl(paths[1]))
    n, b = int(ncfg.get("n_needles", 300)), int(ncfg.get("n_backgrounds", 10))
    rows = build_needle_dev(tok, s2, long_dev, n, b)
    _write("needle", "dev", rows)
    needles = needle_rows(s2, n)
    first = [r for r in rows if r["task"] == next(iter(LENGTHS))]
    info = {"rows": dict(Counter(r["task"] for r in rows)), "n_needles": n, "n_backgrounds": b,
            "components": dict(Counter(component(r) for r in needles)),
            "needle_tokens_median": statistics.median(_n_tokens(tok, r["positive"]) for r in needles),
            "depth_quartiles": [round(x, 3) for x in statistics.quantiles([r["source"]["depth"] for r in first], n=4)],
            "max_tokens": {t: max(_n_tokens(tok, r["positive"]) for r in rows if r["task"] == t) for t in LENGTHS},
            "sources": [str(p) for p in paths]}
    write_json(data_dir("sets", "needle", "info.json"), info)
    log.info("Dev de agulha: %s", info)
    return info
