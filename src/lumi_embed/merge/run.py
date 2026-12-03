"""Grade de merges e escolha no dev (seção 4.5 do plano).

1. Conjunto candidato fixado na config (antes de olhar qualquer teste).
2. Grade: média linear (pesos iguais); SLERP ou interpolação linear em pares com t ∈ {0,25; 0,5; 0,75};
   interpolação da média com a âncora, λ ∈ {0,25; 0,5; 0,75}.
3. Escolha pelo dev (nDCG@10 médio por tarefa; desempate por votos Borda). A mesma ordem decide se o
   merge escolhido fica ou perde para o melhor candidato individual (merge_wins). Com `select` na config, a
   escolha é com guarda: ganhar num dev sem perder em outro (pick_guarded).
4. O escolhido vai para checkpoints/<nome>/model por hard links (sem gastar disco; só o meta.json é
   copiado, porque é reescrito); todos os merges ficam salvos com a receita. As versões descartadas podem
   ser apagadas depois com jobs/embed/prune_merge.py (as notas no dev ficam no merge_report.json).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from ..eval.dev import borda, dev_eval, load_dev_set
from ..utils import EmbedError, ckpt_dir, data_dir, ensure_free_space, run_metadata, write_json
from . import merge as mg

log = logging.getLogger("lumi_embed.merge")


def merge_wins(scored: dict, votes: dict, merge: str, individual: str) -> bool:
    """O merge fica se a nota média no dev supera a do melhor individual; no empate, decide o Borda, como
    na escolha dentro de cada grupo (empate também no Borda: fica o merge). Antes, o empate na média ia
    sempre para o merge: no M-L, o merge empatou com o C3-long (0,9756) com menos votos (7,5 contra 8,5)
    e virou o lumi-emb-long. jobs/embed/choose_release.py aplica a mesma regra (só biblioteca padrão)."""
    def key(v: str) -> tuple:
        return scored[v]["mean_ndcg@10"], votes.get(v, 0)

    return key(merge) >= key(individual)


def pick_guarded(scored: dict, variants: list[str], rule: dict) -> tuple[str, bool]:
    """Escolha com guarda: a maior média nas tarefas `target`, entre as versões que superam o `ref` nelas e cuja
    perda nas tarefas `guard` não passa de `fraction` da perda do `limit` (contra o `ref`). Sem nenhuma
    elegível, a de menor perda, marcada como não elegível (False)."""
    def mean(v: str, prefix: str) -> float:
        x = [m["ndcg@10"] for t, m in scored[v]["tasks"].items() if t.startswith(prefix)]
        return sum(x) / len(x)

    g, t, ref = rule["guard"], rule["target"], rule["ref"]
    floor = mean(ref, g) - float(rule["fraction"]) * max(0.0, mean(ref, g) - mean(rule["limit"], g))
    ok = [v for v in variants if mean(v, g) >= floor and mean(v, t) > mean(ref, t)]
    return (max(ok, key=lambda v: mean(v, t)), True) if ok else (max(variants, key=lambda v: mean(v, g)), False)


def _model(ckpt: str):
    p = ckpt_dir(ckpt) / "model"
    if not (p / "config.json").exists():
        raise EmbedError(f"Candidato ao merge não encontrado: {p} (treine {ckpt} antes).")
    return p


def _weights_bytes(model_dir: Path) -> int:
    return sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors"))


def _link_tree(src: Path, dst: Path) -> None:
    """Cópia de um checkpoint feita de hard links (não gasta disco). O meta.json é copiado de verdade,
    porque é reescrito depois; os pesos nunca são alterados no lugar (os merges gravam em .tmp e renomeiam)."""
    for f in sorted(Path(src).rglob("*")):
        d = dst / f.relative_to(src)
        if f.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        if f.name != "meta.json":
            try:
                os.link(f, d)
                continue
            except OSError:  # outro sistema de arquivos ou sem suporte: copia
                pass
        shutil.copy2(f, d)


def run_merge_grid(cfg: dict) -> dict:
    import torch

    from ..modeling.embedder import LumiEmbedder

    name = cfg["name"]
    cands = [c for c in cfg["candidates"]]
    paths = {c: _model(c) for c in cands}
    refs = {c: _model(c) for c in cfg.get("refs", [])}  # só avaliados no dev, para a regra de escolha
    plan = []
    if cfg.get("avg", True):
        plan.append((f"{name}-avg", lambda: mg.linear(list(paths.values()), ckpt_dir(f"{name}-avg") / "model",
                                                      recipe={"candidates": cands})))
    for a, b in cfg.get("interp_pairs", []):
        for t in cfg.get("interp_t", []):
            vid = f"{name}-interp-{a}-{b}-t{t}"
            plan.append((vid, lambda a=a, b=b, t=t, vid=vid: mg.interp(
                paths[a], paths[b], float(t), ckpt_dir(vid) / "model", recipe={"pair": [a, b]})))
    for a, b in cfg.get("slerp_pairs", []):
        for t in cfg.get("slerp_t", []):
            vid = f"{name}-slerp-{a}-{b}-t{t}"
            plan.append((vid, lambda a=a, b=b, t=t, vid=vid: mg.slerp_merge(
                paths[a], paths[b], float(t), ckpt_dir(vid) / "model", recipe={"pair": [a, b]})))
    anchor = cfg.get("anchor")
    if anchor and cfg.get("base_lambdas"):
        for lam in cfg.get("base_lambdas", []):
            vid = f"{name}-base{lam}"
            plan.append((vid, lambda lam=lam, vid=vid: mg.base_interp(
                _model(anchor), ckpt_dir(f"{name}-avg") / "model", float(lam), ckpt_dir(vid) / "model",
                recipe={"anchor": anchor, "of": f"{name}-avg"})))
    # Espaço: cada versão nova grava um modelo inteiro; refazer uma que já existe usa um a mais, de passagem
    # (.tmp). O escolhido entra por hard links e não conta.
    size = _weights_bytes(paths[cands[0]])
    n_new = sum(not (ckpt_dir(vid) / "model" / "config.json").exists() for vid, _ in plan)
    ensure_free_space(ckpt_dir(name).parent, (n_new + 1) * size * 1.02, f"o merge {name} ({len(plan)} versões)")
    variants: dict[str, object] = {vid: build() for vid, build in plan}
    dv = cfg["dev"]
    dev_rows = load_dev_set([data_dir(x) for x in (dv if isinstance(dv, list) else [dv])])
    scored = {}
    for vid, path in {**refs, **paths, **variants}.items():
        m = LumiEmbedder.from_pretrained(str(path), device="cuda" if torch.cuda.is_available() else "cpu")
        scored[vid] = dev_eval(m, dev_rows)
        log.info("dev %s: %s", vid, scored[vid].get("mean_ndcg@10"))
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    votes = borda(scored)
    best_individual = max(cands, key=lambda c: (scored[c]["mean_ndcg@10"], votes[c]))
    rule, eligible = cfg.get("select"), None
    if rule:
        best, eligible = pick_guarded(scored, list(variants), rule)
    else:
        best = max(variants, key=lambda v: (scored[v]["mean_ndcg@10"], votes[v]))
    out = ckpt_dir(name) / "model"
    if out.exists():
        shutil.rmtree(out)
    _link_tree(Path(variants[best]), out)
    meta = json.loads((out / "meta.json").read_text())
    meta.update(run_metadata(cfg, selected=best, selected_by=rule or "dev mean nDCG@10 (desempate Borda)"))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
    report = {"name": name, "selected": best, "best_individual": best_individual,
              "merge_beats_best_individual_on_dev": merge_wins(scored, votes, best, best_individual),
              "dev": scored, "borda": votes}
    if rule:
        report.update(select=rule, eligible=eligible)
    write_json(ckpt_dir(name) / "merge_report.json", report)
    write_json(ckpt_dir(name) / "summary.json", {"dev": scored[best], "selected": best})
    log.info("%s = %s (dev %.4f; melhor individual %s %.4f)", name, best, scored[best]["mean_ndcg@10"],
             best_individual, scored[best_individual]["mean_ndcg@10"])
    return report
