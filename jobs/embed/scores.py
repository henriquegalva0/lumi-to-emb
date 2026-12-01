#!/usr/bin/env python3
"""Notas de todos os modelos avaliados: MTEB-BR (média das 22), MTEB-PT por família e a suíte smoke.

Só biblioteca padrão: roda na sessão de login, lendo o cache do mteb (results/embed/mteb). A nota de
cada tarefa é a média do main_score sobre os splits/subconjuntos, como no relatório. A média do
MTEB-BR só aparece com as 22 tarefas (senão, "— (n/22)").
Uso (na raiz do clone):  python3 jobs/embed/scores.py [filtro-no-nome-do-modelo ...]   (qualquer um dos filtros)
"""

import json
import statistics
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
cache = root / "results" / "embed" / "mteb" / "results"
FAM = {
    "STS": ["Assin2STS", "SICK-BR-STS", "STSBenchmarkMultilingualSTS"],
    "Cls": ["MassiveIntentClassification", "BrazilianToxicTweetsClassification",
            "HateSpeechPortugueseClassification", "MultiHateClassification", "TweetSentimentClassification"],
    "Ret": ["MultiLongDocRetrieval", "WikipediaRetrievalMultilingual", "WebFAQRetrieval"],
    "Rer": ["MultiLongDocReranking", "WikipediaRerankingMultilingual", "XGlueWPRReranking"],
}
SMOKE = ["FaqBacenRetrieval", "AssinSTS", "Assin2STS", "SICK-BR-STS"]
# Categorias do MTEB-BR (mteb_pt.TASKS_BY_CATEGORY, v2.0.0), para ver onde estão as diferenças.
BR_CAT = {
    "Cls": ["HateBR", "ToxSynPT", "FactckBrClassification", "PortuLexRRIP"],
    "MLCls": ["BrighterEmotionMultilabelClassification"],
    "Pair": ["AssinRTE", "InferBR"],
    "STS": ["AssinSTS", "Assin2STS"],
    "Clust": ["WikipediaPTCategoriesClusteringP2P", "MedPTClustering", "JurisTCUClusteringP2P",
              "SciELOClusteringP2P", "StackoverflowPtClustering"],
    "Ret": ["Quati", "JurisTCU", "BRTaxQAR", "FaQuADIR", "MedPTRetrieval", "FaqBacenRetrieval"],
    "Rer": ["QuatiReranking", "JurisTCUReranking"],
}


def fam_cols(s: dict[str, float], groups: dict[str, list[str]], width: int) -> str:
    return "  ".join(f"{100 * statistics.mean(s[t] for t in ts):{width}.1f}" if all(t in s for t in ts)
                     else f"{'—':>{width}s}" for ts in groups.values())


def scores(model_dir: Path, lang: str = "por") -> dict[str, float]:
    """Nota por tarefa só com os subconjuntos do idioma (o MTEB eng v2 grava o MassiveIntent em inglês
    numa pasta de revisão separada); junta todas as revisões, e o arquivo mais recente vale por subconjunto."""
    entries: dict[str, dict] = {}
    for f in model_dir.rglob("*.json"):
        if f.name == "model_meta.json":
            continue
        try:
            j = json.loads(f.read_text())
        except ValueError:
            continue
        name, mtime = j.get("task_name", f.stem), f.stat().st_mtime
        for split, es in (j.get("scores") or {}).items():
            for e in es if isinstance(es, list) else []:
                if not (isinstance(e, dict) and "main_score" in e):
                    continue
                langs = e.get("languages") or []
                if langs and not any(str(x).split("-")[0] == lang for x in langs):
                    continue
                key = (split, e.get("hf_subset"))
                task = entries.setdefault(name, {})
                if key not in task or mtime > task[key][1]:
                    task[key] = (e["main_score"], mtime)
    return {t: sum(v for v, _ in d.values()) / len(d) for t, d in entries.items() if d}


br_file = root / "results" / "embed" / "suites" / "mteb_br.json"
br = json.loads(br_file.read_text()) if br_file.exists() else []
filts = sys.argv[1:] or [""]
if not cache.exists():
    sys.exit(f"Sem resultados em {cache}")
models = [(d.name, scores(d)) for d in sorted(p for p in cache.iterdir()
                                               if p.is_dir() and any(f in p.name for f in filts))]
print("MTEB-BR (média das 22) | MTEB-PT por família | smoke")
print(f"{'modelo':42s} {'MTEB-BR':>14s}  " + "  ".join(f"{k:>5s}" for k in FAM) + "   smoke (" + ", ".join(SMOKE) + ")")
for name, s in models:
    got = [t for t in br if t in s]
    mbr = f"{100 * statistics.mean(s[t] for t in got):.2f}" if br and len(got) == len(br) else f"— ({len(got)}/{len(br)})"
    smoke = " ".join(f"{100 * s[t]:.1f}" if t in s else "—" for t in SMOKE)
    print(f"{name:42s} {mbr:>14s}  {fam_cols(s, FAM, 5)}   {smoke}")
print("\nMTEB-BR por categoria (média das tarefas de cada uma; entre parênteses, quantas)")
print(f"{'modelo':42s} " + "  ".join(f"{k + f'({len(v)})':>8s}" for k, v in BR_CAT.items()))
for name, s in models:
    print(f"{name:42s} {fam_cols(s, BR_CAT, 8)}")

# Contexto longo: LongEmbed (inglês, média das 6 tarefas, cada uma sobre todos os comprimentos) e MLDR-pt
# com documentos de até 8k tokens (pasta "<modelo>-L8192" do cache).
LEMB = ["LEMBNarrativeQARetrieval", "LEMBNeedleRetrieval", "LEMBPasskeyRetrieval", "LEMBQMSumRetrieval",
        "LEMBSummScreenFDRetrieval", "LEMBWikimQARetrieval"]
long_rows = []
for name, _ in models:
    if name.endswith("-L8192"):
        continue
    le = scores(cache / name, "eng")
    ml = scores(cache / f"{name}-L8192").get("MultiLongDocRetrieval") if (cache / f"{name}-L8192").is_dir() else None
    if any(t in le for t in LEMB) or ml is not None:
        long_rows.append((name, le, ml))
if long_rows:
    print("\nContexto longo: LongEmbed (média das 6 e por tarefa) e MLDR-pt em 8k tokens")
    print(f"{'modelo':42s} {'LongEmb':>8s} {'MLDR8k':>7s}  " + "  ".join(f"{t[4:10]:>6s}" for t in LEMB))
    for name, le, ml in long_rows:
        mean = f"{100 * statistics.mean(le[t] for t in LEMB):.2f}" if all(t in le for t in LEMB) else "—"
        print(f"{name:42s} {mean:>8s} {f'{100 * ml:.2f}' if ml is not None else '—':>7s}  "
              + "  ".join(f"{100 * le[t]:6.1f}" if t in le else f"{'—':>6s}" for t in LEMB))
