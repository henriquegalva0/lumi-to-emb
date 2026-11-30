"""Treino contrastivo (estágios S1, S2, S-long e a referência R1) — seções 3.4 e 3.6 do plano.

Uma configuração (configs/embed/train/<ID>.yaml) define um checkpoint. O treino:
- parte de `init` (o lumi-4b do Hub ou um checkpoint anterior, com pesos já fundidos);
- usa LoRA (peft) ou fine-tuning completo (pesos mestres fp32 + autocast bf16);
- com perda `hn` acumula gradiente por micro-lote; com `inbatch` usa GradCache,
  para o batch efetivo valer como conjunto de negativos;
- salva o estado a cada `save_every_min` minutos e ao receber SIGTERM, e retoma sozinho;
- avalia no dev a cada `eval_every` passos e no fim;
- no fim funde o LoRA e exporta o embedder (HF + Sentence-Transformers) com semente,
  commit e configuração (regra A.3).
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import shutil
import signal
import socket
import time
from pathlib import Path

import torch

from ..modeling.embedder import EmbedSpec, LumiEmbedder, format_query
from ..modeling.export import save_embedder
from ..utils import (EmbedError, ckpt_dir, data_dir, ensure_free_space, iter_jsonl, run_metadata,
                     seed_everything, write_json)
from .gradcache import gradcache_step
from .losses import LossConfig, contrastive_loss, multipos_loss

log = logging.getLogger("lumi_embed.train")

DEFAULT_LORA_TARGETS = ["in_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
# `out_proj` dos mixers Mamba fica de fora: no treino, o kernel fundido do Mamba-2 recebe
# `out_proj.weight` diretamente, então um adaptador ali seria ignorado no treino e aplicado
# na inferência.


# --------------------------------------------------------------------------- dados


def resolve_data(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else data_dir(path)


def load_examples(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        raise EmbedError(f"Conjunto de treino não encontrado: {path}. Rode as etapas de dados antes.")
    rows = list(iter_jsonl(path, limit))
    if not rows:
        raise EmbedError(f"Conjunto vazio: {path}")
    return rows


def example_texts(ex: dict, spec: EmbedSpec, k_neg: int, neg_field: str = "negatives"):
    """(query, positivo, [negativos]) já com instrução aplicada (na query; nos dois lados se simétrico)."""
    inst = ex.get("instruction") or None
    q = format_query(ex["query"], inst, spec)
    symmetric = ex.get("task") in ("sts", "bitext", "clustering") or ex.get("symmetric", False)
    side = (lambda t: format_query(t, inst, spec)) if symmetric else (lambda t: t)
    pos = side(ex["positive"])
    negs = [side(n["text"] if isinstance(n, dict) else n) for n in (ex.get(neg_field) or [])[:k_neg]]
    return q, pos, negs


MULTIPOS_SEP = "\n\n"  # entre os documentos de uma emenda (o mesmo de data/anint.py)


def load_docs(path: Path) -> list[str]:
    """Documentos originais do AnInter (sets/anint/golds.jsonl), na ordem do índice `gold` dos exemplos."""
    if not path.exists():
        raise EmbedError(f"Documentos do AnInter não encontrados: {path}. Rode `data anint` antes.")
    return [r["text"] for r in iter_jsonl(path)]


def multipos_texts(ex: dict, spec: EmbedSpec, k_neg: int, docs: list[str], n_pos: int, rng: random.Random,
                   neg_field: str = "negatives"):
    """(query, chave, [(positivo, chaves)], [negativos]) para a perda multipos.

    Exemplo do AnInter (campo `gold`): chave = o documento original; positivos = o original e até n_pos − 1
    emendas sorteadas entre as que o contêm (`windows`, listas de índices em `docs`). Cada documento leva as
    chaves de todos os originais que contém: ele é positivo para cada uma dessas queries, e negativo para as
    outras do lote. Exemplo comum (replay do S2): um positivo só, com chave própria.
    """
    q, pos, negs = example_texts(ex, spec, k_neg, neg_field)
    if "gold" not in ex:
        key = ("r", str(ex.get("id") or ex["query"]))
        return q, key, [(pos, frozenset([key]))], negs
    key = ("g", int(ex["gold"]))
    wins = list(ex.get("windows") or [])
    if len(wins) > n_pos - 1:
        wins = rng.sample(wins, n_pos - 1)
    positives = [(pos, frozenset([key]))] + [
        (MULTIPOS_SEP.join(docs[j] for j in w), frozenset(("g", int(j)) for j in w)) for w in wins]
    return q, key, positives, negs


# --------------------------------------------------------------------------- modelo


def resolve_init(init: str) -> tuple[str, str | None]:
    """'hf:repo@rev' → (repo, rev); 'ckpt:ID' → (checkpoints/ID/model, None); caminho local."""
    if init.startswith("hf:"):
        repo, _, rev = init[3:].partition("@")
        return repo, rev or None
    if init.startswith("ckpt:"):
        path = ckpt_dir(init[5:]) / "model"
        if not (path / "config.json").exists():
            raise EmbedError(f"Checkpoint de partida não encontrado: {path} (treine {init[5:]} antes).")
        return str(path), None
    return init, None


def build_model(cfg: dict, device) -> LumiEmbedder:
    tcfg = cfg["train"]
    full = tcfg.get("method", "lora") == "full"
    path, rev = resolve_init(cfg["init"])
    model = LumiEmbedder.from_pretrained(
        path,
        revision=rev,
        spec=cfg.get("embedding", {}),
        dtype=torch.float32 if full else torch.bfloat16,
        attn_implementation=cfg.get("model", {}).get("attn_implementation", "sdpa"),
        use_hub_kernels=cfg.get("model", {}).get("use_hub_kernels", True),
        device=device,
    )
    if tcfg.get("gradient_checkpointing", True):
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if full:
        for p in model.backbone.parameters():
            p.requires_grad_(True)
    else:
        from peft import LoraConfig, get_peft_model

        lcfg = tcfg.get("lora", {})
        lora = LoraConfig(
            r=int(lcfg.get("r", 16)),
            lora_alpha=int(lcfg.get("alpha", 16)),
            lora_dropout=float(lcfg.get("dropout", 0.0)),
            target_modules=lcfg.get("target_modules", DEFAULT_LORA_TARGETS),
            bias="none",
        )
        model.backbone = get_peft_model(model.backbone, lora)
        for n, p in model.backbone.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()  # adaptadores em fp32; base congelada em bf16
    n_train = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.backbone.parameters())
    log.info("Parâmetros treináveis: %.1fM de %.2fB (%s)", n_train / 1e6, n_all / 1e9, tcfg.get("method", "lora"))
    return model


# --------------------------------------------------------------------------- estado


class TrainState:
    def __init__(self, out: Path):
        self.dir = out / "train_state"

    def exists(self) -> bool:
        return (self.dir / "state.json").exists()

    def save(self, model, optim, sched, info: dict) -> None:
        tmp = self.dir.with_name("train_state.tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        trainable = {n: p.detach().cpu() for n, p in model.backbone.named_parameters() if p.requires_grad}
        torch.save(trainable, tmp / "trainable.pt")
        torch.save({"optim": optim.state_dict(), "sched": sched.state_dict(),
                    "rng": {"py": random.getstate(), "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
                   tmp / "optim.pt")
        (tmp / "state.json").write_text(json.dumps(info, indent=2))
        if self.dir.exists():
            shutil.rmtree(self.dir)
        tmp.rename(self.dir)

    def load(self, model, optim, sched) -> dict:
        trainable = torch.load(self.dir / "trainable.pt", map_location="cpu")
        params = dict(model.backbone.named_parameters())
        with torch.no_grad():
            for n, t in trainable.items():
                params[n].copy_(t.to(params[n].device, params[n].dtype))
        st = torch.load(self.dir / "optim.pt", map_location="cpu", weights_only=False)
        optim.load_state_dict(st["optim"])
        sched.load_state_dict(st["sched"])
        random.setstate(st["rng"]["py"])
        torch.set_rng_state(st["rng"]["torch"])
        if st["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        return json.loads((self.dir / "state.json").read_text())


class TrainLock:
    """Um treino por checkpoint de cada vez. Um job que chega com o checkpoint já em treino noutro job pede
    a vez (arquivo `handoff`) e espera: o job em curso salva o estado no fim do passo e sai, e o novo continua
    dali. Serve para levar um treino de uma classe de GPU para outra (ex.: da menor para a B200) sem dois
    jobs gravando o mesmo estado, log e best_adapter.pt. O lock recebe um batimento a cada passo; sem
    batimento há STALE segundos (job morto ou cancelado), ele é ignorado."""

    STALE = 30 * 60  # maior que uma avaliação no dev na classe menor de GPU (~15 min)

    def __init__(self, out: Path, poll: float = 20.0, wait_max: float = 60 * 60):
        self.file, self.handoff = out / "train.lock", out / "handoff"
        self.me = f"{socket.gethostname()}:{os.getpid()}:{time.time():.3f}"
        self.tmp = out / f"train.lock.{os.getpid()}.{id(self)}.tmp"
        self.poll, self.wait_max = poll, wait_max

    def holder(self) -> dict | None:
        for _ in range(5):  # o outro job pode estar trocando o arquivo neste instante: tenta de novo
            try:
                h = json.loads(self.file.read_text())
                break
            except FileNotFoundError:
                return None
            except (OSError, ValueError):
                time.sleep(0.1)
        else:
            return None
        return h if time.time() - float(h.get("t", 0)) < self.STALE else None

    def acquire(self) -> None:
        h = self.holder()
        if h and h.get("who") != self.me:
            log.warning("Outro job treina este checkpoint (%s): pedindo a vez e esperando ele salvar o estado.",
                        h.get("who"))
            self.handoff.write_text(self.me)
            t0 = time.time()
            while (h := self.holder()) and h.get("who") != self.me:
                if time.time() - t0 > self.wait_max:
                    raise EmbedError(f"O job {h.get('who')} não liberou o treino em {self.wait_max / 60:.0f} min.")
                time.sleep(self.poll)
            log.info("Vez recebida: o outro job salvou o estado e saiu.")
        if self.handoff.exists() and self.handoff.read_text() == self.me:
            self.handoff.unlink()
        self.beat()

    def beat(self) -> None:
        """Grava num temporário e troca de uma vez: quem lê nunca vê o arquivo pela metade (e acharia o lock
        livre). Se a troca falhar (Windows, com o arquivo aberto por quem lê), o próximo passo tenta de novo."""
        self.tmp.write_text(json.dumps({"who": self.me, "t": time.time()}))
        for _ in range(5):
            try:
                os.replace(self.tmp, self.file)
                return
            except PermissionError:
                time.sleep(0.05)
        self.tmp.unlink(missing_ok=True)

    def handoff_requested(self) -> bool:
        try:
            return self.handoff.read_text() != self.me
        except OSError:
            return False

    def release(self) -> None:
        try:
            if json.loads(self.file.read_text()).get("who") == self.me:
                self.file.unlink()
        except (OSError, ValueError):
            pass


# --------------------------------------------------------------------------- laço


def warmup_steps(tcfg: dict, total: int) -> int:
    """Passos de aquecimento: `warmup_steps` explícito ou `warmup_ratio` × total (padrão 10 %).

    A proporção acompanha a escala: com 195 passos no S1, 100 passos fixos seriam metade do treino,
    e numa varredura de LR curta a taxa nunca chegaria ao valor testado.
    """
    if tcfg.get("warmup_steps") is not None:
        return int(tcfg["warmup_steps"])
    return max(1, math.ceil(float(tcfg.get("warmup_ratio", 0.1)) * total))


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return f


def train(cfg: dict, ckpt_id: str, *, max_minutes: float | None = None, dev_eval_fn=None) -> Path:
    out = ckpt_dir(ckpt_id)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model" / "meta.json").exists():
        log.info("%s já está treinado em %s (apague a pasta para refazer).", ckpt_id, out / "model")
        return out / "model"
    lock = TrainLock(out)
    lock.acquire()
    try:
        return _train(cfg, ckpt_id, lock, max_minutes=max_minutes, dev_eval_fn=dev_eval_fn)
    finally:
        lock.release()


def _train(cfg: dict, ckpt_id: str, lock: TrainLock, *, max_minutes: float | None = None, dev_eval_fn=None) -> Path:
    tcfg = cfg["train"]
    seed = int(cfg.get("seed", 1234))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ckpt_dir(ckpt_id)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model" / "meta.json").exists():
        log.info("%s já está treinado em %s (apague a pasta para refazer).", ckpt_id, out / "model")
        return out / "model"
    ensure_free_space(out, float(tcfg.get("min_free_gb", 20)) * 1e9, f"o treino {ckpt_id} (estado e modelo exportado)")

    data = load_examples(resolve_data(cfg["data"]["train"]), cfg["data"].get("limit"))
    dev = None
    if cfg["data"].get("dev") and dev_eval_fn is not None:
        dv = cfg["data"]["dev"]
        devp = [resolve_data(x) for x in (dv if isinstance(dv, list) else [dv])]
        if all(x.exists() for x in devp):
            from ..eval.dev import load_dev_set

            dev = load_dev_set(devp)
            log.info("dev: %d exemplos + distratores %s", len(dev.rows),
                     {t: len(v) for t, v in dev.distractors.items()})
    spec = EmbedSpec.from_dict(cfg.get("embedding", {}))
    loss_cfg = LossConfig.from_dict(cfg.get("loss", {}))
    k_neg = int(cfg["data"].get("negatives_per_example", 1))
    neg_field = cfg["data"].get("negatives_field", "negatives")
    docs: list[str] = []
    if loss_cfg.mode == "multipos":
        docs = load_docs(resolve_data(cfg["data"]["docs"]))
        n_pos = int(cfg["data"].get("positives_per_example", 21))
    keep_best = bool(tcfg.get("keep_best", False))
    if keep_best and tcfg.get("method", "lora") != "lora":
        raise EmbedError("keep_best guarda só os adaptadores LoRA; use method: lora.")
    batch = int(tcfg["batch_size"])
    micro = int(tcfg.get("micro_batch", 16))
    epochs = float(tcfg.get("epochs", 1))
    steps_per_epoch = max(1, len(data) // batch)
    total = int(tcfg.get("max_steps") or math.ceil(steps_per_epoch * epochs))
    log.info("%s: %d exemplos, batch %d, %d passos (%.2f épocas), perda %s, %d negativo(s)/exemplo",
             ckpt_id, len(data), batch, total, total / steps_per_epoch, loss_cfg.mode, k_neg)

    model = build_model(cfg, device)
    model.train()
    params = [p for p in model.backbone.parameters() if p.requires_grad]
    ocfg = tcfg.get("optimizer", {})
    optim = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=float(ocfg.get("weight_decay", 0.01)),
                              betas=tuple(ocfg.get("betas", (0.9, 0.999))), fused=device.type == "cuda")
    warmup = warmup_steps(tcfg, total)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda(warmup, total))
    log.info("%s: %d passos (aquecimento %d), lr %.2e, lote %d", ckpt_id, total, warmup, float(tcfg["lr"]),
             int(tcfg["batch_size"]))

    state = TrainState(out)
    step, epoch, cursor = 0, 0, 0
    if state.exists():
        info = state.load(model, optim, sched)
        step, epoch, cursor = info["step"], info["epoch"], info["cursor"]
        log.info("Retomando %s do passo %d (época %d)", ckpt_id, step, epoch)
    # keep_best: os adaptadores LoRA do melhor passo no dev (média por tarefa) ficam em best_adapter.pt e
    # voltam ao modelo antes da fusão. Na retomada, o melhor valor vem do train_log.jsonl.
    best_file, best = out / "best_adapter.pt", {"dev": -1.0, "step": None}
    if keep_best and (out / "train_log.jsonl").exists() and best_file.exists():
        for line in (out / "train_log.jsonl").read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("dev") and r["step"] <= step and r["dev"]["mean_ndcg@10"] > best["dev"]:
                best = {"dev": r["dev"]["mean_ndcg@10"], "step": r["step"]}

    def order_for(ep: int) -> list[int]:
        idx = list(range(len(data)))
        random.Random(seed * 1000 + ep).shuffle(idx)
        return idx

    order = order_for(epoch)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    log_path = out / "train_log.jsonl"
    t_start = last_save = time.time()
    save_every = float(tcfg.get("save_every_min", 30)) * 60
    eval_every = int(tcfg.get("eval_every", 0) or 0)
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    phase = (spec.max_length, micro)

    while step < total and not stop["flag"]:
        if cursor + batch > len(order):
            epoch, cursor = epoch + 1, 0
            order = order_for(epoch)
        idx = order[cursor : cursor + batch]
        cursor += batch
        t0 = time.time()
        micro_now = micro
        # currículo de comprimento (S-long): [fração, tokens] ou [fração, tokens, micro-lote]. O micro-lote só
        # muda a memória: com a perda hn cada linha usa só os próprios negativos, e o gradiente é o mesmo.
        for entry in tcfg.get("length_schedule", []):
            if step >= float(entry[0]) * total:
                spec.max_length = int(entry[1])
                micro_now = int(entry[2]) if len(entry) > 2 else micro
        if (spec.max_length, micro_now) != phase:
            phase = (spec.max_length, micro_now)
            log.info("Fase a partir do passo %d: até %d tokens, micro-lote %d", step + 1, *phase)
        if loss_cfg.mode == "multipos":
            rng = random.Random(seed * 1_000_003 + step)
            rows = [multipos_texts(data[i], spec, k_neg, docs, n_pos, rng, neg_field) for i in idx]
        else:
            rows = [example_texts(data[i], spec, k_neg, neg_field) for i in idx]
        optim.zero_grad(set_to_none=True)
        with autocast:
            loss = _step(model, rows, loss_cfg, micro_now, spec, device)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("max_grad_norm", 1.0)))
        optim.step()
        sched.step()
        step += 1
        rec = {"step": step, "epoch": epoch, "loss": round(loss, 5), "lr": sched.get_last_lr()[0],
               "grad_norm": round(float(grad_norm), 4), "sec": round(time.time() - t0, 2)}
        if step % int(tcfg.get("log_every", 10)) == 0 or step == 1:
            log.info("passo %d/%d | perda %.4f | lr %.2e | norma %.3f | %.1fs", step, total, loss, rec["lr"],
                     rec["grad_norm"], rec["sec"])
        if dev is not None and eval_every and step % eval_every == 0:
            rec["dev"] = dev_eval_fn(model, dev)
            log.info("dev no passo %d: %s", step, rec["dev"])
            if keep_best and rec["dev"]["mean_ndcg@10"] > best["dev"]:
                best = {"dev": rec["dev"]["mean_ndcg@10"], "step": step}
                torch.save({n: p.detach().cpu() for n, p in model.backbone.named_parameters() if p.requires_grad},
                           best_file)
                log.info("melhor no dev até aqui (passo %d): adaptadores salvos", step)
            model.train()
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        lock.beat()
        if lock.handoff_requested():  # outro job (ex.: na B200) pediu a vez: salva e sai
            state.save(model, optim, sched, {"step": step, "epoch": epoch, "cursor": cursor})
            log.warning("Outro job pediu a vez: estado salvo no passo %d; este job termina aqui.", step)
            return out
        elapsed_min = (time.time() - t_start) / 60
        out_of_time = max_minutes is not None and elapsed_min >= max_minutes
        if time.time() - last_save > save_every or out_of_time:
            state.save(model, optim, sched, {"step": step, "epoch": epoch, "cursor": cursor})
            last_save = time.time()
            if out_of_time and step < total:
                log.warning("Tempo limite de %.0f min atingido; estado salvo. Reenvie o job para continuar.", max_minutes)
                return out
    if stop["flag"]:
        state.save(model, optim, sched, {"step": step, "epoch": epoch, "cursor": cursor})
        log.warning("SIGTERM recebido: estado salvo no passo %d. Reenvie o job para continuar.", step)
        return out

    # ---- fim: volta ao melhor passo no dev (keep_best), funde LoRA, avalia e exporta
    if keep_best and dev is not None and eval_every:
        last = dev_eval_fn(model, dev) if step % eval_every else None
        if last is not None and last["mean_ndcg@10"] > best["dev"]:
            best = {"dev": last["mean_ndcg@10"], "step": step}
        elif best["step"] is not None and best["step"] != step:
            sd = torch.load(best_file, map_location="cpu")
            for n, p in model.backbone.named_parameters():
                if n in sd:
                    p.data.copy_(sd[n].to(p.device, p.dtype))
            log.info("keep_best: adaptadores do passo %d (dev %.4f), não do último (%d)", best["step"],
                     best["dev"], step)
    if hasattr(model.backbone, "merge_and_unload"):
        model.backbone = model.backbone.merge_and_unload()
    model.eval()
    dev_metrics = dev_eval_fn(model, dev) if dev is not None else None
    meta = run_metadata(cfg, ckpt_id=ckpt_id, seed=seed, steps=step, epochs_done=step / steps_per_epoch,
                        hub_kernels=model.kernel_info,
                        n_train=len(data), dev=dev_metrics,
                        best_step=best["step"] if keep_best else None,
                        train_minutes=round((time.time() - t_start) / 60, 1))
    save_embedder(model, out / "model", meta=meta)
    write_json(out / "summary.json", {k: v for k, v in meta.items() if k != "config"})
    if state.dir.exists() and not tcfg.get("keep_train_state", False):
        shutil.rmtree(state.dir)
    log.info("%s pronto: %s | dev: %s", ckpt_id, out / "model", dev_metrics)
    return out / "model"


def _encode(model, texts: list[str], spec: EmbedSpec, device, grad: bool):
    enc = model.tokenize(texts, spec.max_length)
    with torch.set_grad_enabled(grad):
        return model(enc["input_ids"].to(device), enc["attention_mask"].to(device))


def _flatten(rows):
    qs = [r[0] for r in rows]
    ps = [r[1] for r in rows]
    negs, owner = [], []
    for i, r in enumerate(rows):
        negs.extend(r[2])
        owner.extend([i] * len(r[2]))
    return qs, ps, negs, owner


def _doc_ids(texts: list[str], device) -> torch.Tensor:
    return torch.tensor([hash(t) & 0x7FFFFFFFFFFF for t in texts], device=device)


def multipos_batch(rows) -> tuple[list[str], list[str], torch.Tensor, torch.Tensor]:
    """Queries, documentos únicos do lote (do mais longo ao mais curto, para os micro-lotes do GradCache
    terem comprimentos parecidos), máscara [B, M] de positivos e a coluna do original de cada query."""
    keys: dict[str, set] = {}
    for _, _, positives, negs in rows:
        for text, ks in positives:
            keys.setdefault(text, set()).update(ks)
        for text in negs:
            keys.setdefault(text, set())
    docs = sorted(keys, key=len, reverse=True)
    col = {t: i for i, t in enumerate(docs)}
    mask = torch.zeros(len(rows), len(docs), dtype=torch.bool)
    for i, (_, key, _, _) in enumerate(rows):
        for t, ks in keys.items():
            if key in ks:
                mask[i, col[t]] = True
    origin = torch.tensor([col[r[2][0][0]] for r in rows], dtype=torch.long)
    return [r[0] for r in rows], docs, mask, origin


def _step(model, rows, loss_cfg: LossConfig, micro: int, spec: EmbedSpec, device) -> float:
    if loss_cfg.mode == "multipos":
        qs, docs, mask, origin = multipos_batch(rows)
        encs = [model.tokenize(qs, spec.max_length), model.tokenize(docs, spec.max_length)]
        encs = [{k: v.to(device) for k, v in e.items()} for e in encs]
        mask, origin = mask.to(device), origin.to(device)

        def mp_loss(leaves):
            return multipos_loss(leaves[0], leaves[1], mask, origin, loss_cfg)

        return gradcache_step(model, encs, mp_loss, chunk=micro)
    if loss_cfg.mode == "inbatch":
        qs, ps, negs, owner = _flatten(rows)
        encs = [model.tokenize(qs, spec.max_length), model.tokenize(ps, spec.max_length),
                model.tokenize(negs, spec.max_length) if negs else None]
        encs = [None if e is None else {k: v.to(device) for k, v in e.items()} for e in encs]
        owner_t = torch.tensor(owner, device=device, dtype=torch.long)
        pos_ids, neg_ids = _doc_ids(ps, device), _doc_ids(negs, device) if negs else None

        def loss_fn(leaves):
            q, p, n = leaves
            return contrastive_loss(q, p, n, owner_t, loss_cfg, pos_ids, neg_ids)

        return gradcache_step(model, encs, loss_fn, chunk=micro)
    # hn: a perda é por linha; acumula gradiente por micro-lote de queries
    total = 0.0
    b = len(rows)
    for i in range(0, b, micro):
        part = rows[i : i + micro]
        qs, ps, negs, owner = _flatten(part)
        q = _encode(model, qs, spec, device, True)
        p = _encode(model, ps, spec, device, True)
        n = _encode(model, negs, spec, device, True) if negs else None
        owner_t = torch.tensor(owner, device=device, dtype=torch.long)
        loss = contrastive_loss(q, p, n, owner_t, loss_cfg) * (len(part) / b)
        loss.backward()
        total += float(loss.detach())
    return total
