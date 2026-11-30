#!/usr/bin/env python3
"""Cria checkpoints/lumi-emb a partir do relatório do merge, pela regra fixada antes dos testes.

Regra (seção 4.5 do plano; docs/embed/PIPELINE.md): o modelo publicado é o melhor no dev entre os
merges e os checkpoints finais. Se o merge escolhido supera o melhor checkpoint individual na nota
média do dev, o lumi-emb é o merge; no empate, decide o Borda, como dentro de cada grupo (empate também
no Borda: o merge); senão, é o melhor individual. Os benchmarks NÃO entram na escolha (escolher pelo
MTEB-BR seria selecionar no próprio teste que reportamos). A regra é recalculada a partir das notas do
merge_report.json (a mesma de lumi_embed.merge.run.merge_wins): os relatórios antigos gravaram a regra
anterior, em que o empate na média ia sempre para o merge.

Monta checkpoints/lumi-emb/model a partir de <origem>/model e grava checkpoints/lumi-emb/choice.json com
a proveniência. Os arquivos de pesos (>= 64 MB) entram como hard links: instantâneo e sem ocupar disco
(copiar 8 GB na sessão de login morre se a conexão cair). Nada escreve nesses arquivos depois: o merge
e o --force apagam e recriam a pasta, o que só remove o link. Os arquivos pequenos são copiados, para o
meta.json do lumi-emb não alterar o da origem. Só biblioteca padrão: roda na sessão de login.
Uso (na raiz do clone):  python3 jobs/embed/choose_release.py [MERGE=M-C] [NOME=lumi-emb] [--force]

Checkpoint treinado, sem merge (ex.: o estágio AnInter): --checkpoint ID [NOME=lumi-emb-long] [--rule TEXTO].
Aqui o script não decide nada: a decisão vem do critério fixado antes (DECISIONS.md), calculado pelo
relatório (seção "Estágio AnInter"); o choice.json grava a regra e a origem.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

GATE_RULE = ("critério do estágio AnInter, fixado antes do treino (DECISIONS.md): a etapa escolhida pelo dev "
             "supera o C3-long no LongEmbed e no MLDR-pt em 8k, sem perda significativa no MTEB-BR (Δ pareado "
             "negativo com p < 0,05 reprova).")
root = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="Cria a pasta de uma release (lumi-emb, lumi-emb-long).")
ap.add_argument("names", nargs="*", help="[MERGE=M-C] [NOME=lumi-emb]; com --checkpoint, só [NOME=lumi-emb-long]")
ap.add_argument("--force", action="store_true")
ap.add_argument("--checkpoint", default=None, help="promove este checkpoint treinado, sem merge")
ap.add_argument("--rule", default=None, help="regra que justificou a promoção (com --checkpoint)")
a = ap.parse_args()
force = a.force
ck = root / "checkpoints"
if a.checkpoint:
    merge, name, src, r = None, (a.names[0] if a.names else "lumi-emb-long"), a.checkpoint, None
else:
    merge = a.names[0] if a.names else "M-C"
    name = a.names[1] if len(a.names) > 1 else "lumi-emb"
    rep_file = ck / merge / "merge_report.json"
    if not rep_file.exists():
        sys.exit(f"Sem {rep_file}: o merge {merge} ainda não terminou.")
    r = json.loads(rep_file.read_text())
    dev, votes = r["dev"], r.get("borda", {})

    def key(v: str) -> tuple:
        return dev[v]["mean_ndcg@10"], votes.get(v, 0)

    src = merge if key(r["selected"]) >= key(r["best_individual"]) else r["best_individual"]
src_model = ck / src / "model"
if not (src_model / "config.json").exists():
    sys.exit(f"Checkpoint de origem incompleto: {src_model}")
out = ck / name
if out.exists() and not force:
    sys.exit(f"{out} já existe. Confira {out / 'choice.json'}; para refazer, rode de novo com --force.")


def link_or_copy(s: str, d: str) -> str:
    if os.path.getsize(s) >= 64 << 20:
        try:
            os.link(s, d)
            return d
        except OSError:  # outro sistema de arquivos ou sem suporte: copia
            pass
    return shutil.copy2(s, d)


if a.checkpoint:
    summ = json.loads((ck / src / "summary.json").read_text()) if (ck / src / "summary.json").exists() else {}
    choice = {"name": name, "source": src, "merge": None, "merge_selected_variant": None, "best_individual": None,
              "rule": a.rule or GATE_RULE, "dev_mean_ndcg@10": {"source": (summ.get("dev") or {}).get("mean_ndcg@10")},
              "best_step": summ.get("best_step")}
else:
    choice = {
        "name": name,
        "source": src,
        "merge": merge,
        "merge_selected_variant": r["selected"],
        "best_individual": r["best_individual"],
        "rule": "o merge, se a nota média no dev (nDCG@10) supera a do melhor individual; no empate, decide o "
                "Borda (empate também no Borda: o merge); senão, o melhor individual. Benchmarks não entram na "
                "escolha.",
        "dev_mean_ndcg@10": {"merge": dev[r["selected"]]["mean_ndcg@10"],
                             "best_individual": dev[r["best_individual"]]["mean_ndcg@10"]},
        "dev_borda": {"merge": votes.get(r["selected"]), "best_individual": votes.get(r["best_individual"])},
        "merge_report": str(rep_file.relative_to(root)),
    }
tmp = ck / f"{name}.tmp"
if tmp.exists():
    shutil.rmtree(tmp)
tmp.mkdir()
shutil.copytree(src_model, tmp / "model", copy_function=link_or_copy)
meta_file = tmp / "model" / "meta.json"
meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
meta["release"] = {k: choice[k] for k in ("name", "source", "merge_selected_variant", "rule")}
meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
(tmp / "choice.json").write_text(json.dumps(choice, indent=2, ensure_ascii=False) + "\n")
if (ck / src / "summary.json").exists():
    shutil.copy(ck / src / "summary.json", tmp / "summary.json")
if out.exists():
    shutil.rmtree(out)
tmp.rename(out)
if a.checkpoint:
    print(f"{name} = {src} (checkpoint promovido: {choice['rule']})")
else:
    label = f"{src} ({r['selected']})" if src == merge else src
    print(f"{name} = {label}")
    print(f"dev: merge {choice['dev_mean_ndcg@10']['merge']:.4f} | melhor individual {r['best_individual']} "
          f"{choice['dev_mean_ndcg@10']['best_individual']:.4f}")
print(f"gravado em {out}")
