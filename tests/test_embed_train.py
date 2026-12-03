"""Perdas, GradCache, laço de treino (LoRA e completo), retomada, MNTP e merges — no NemotronH minúsculo."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import torch.nn.functional as F  # noqa: E402

from embed_fixtures import build_tiny_backbone_dir, tiny_config  # noqa: E402
from lumi_embed.eval.dev import borda, dev_eval  # noqa: E402
from lumi_embed.merge import merge as mg  # noqa: E402
from lumi_embed.modeling.embedder import LumiEmbedder  # noqa: E402
from lumi_embed.modeling.export import save_embedder  # noqa: E402
from lumi_embed.train.gradcache import gradcache_step  # noqa: E402
from lumi_embed.train.losses import LossConfig, contrastive_loss, info_nce  # noqa: E402

TINY_LORA = {"r": 4, "alpha": 8, "target_modules": ["in_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj",
                                                       "down_proj"]}


def _unit(n, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


def test_hn_loss_matches_manual_with_ragged_negatives():
    q, p, n = _unit(3), _unit(3, seed=1), _unit(4, seed=2)
    owner = torch.tensor([0, 0, 2, 1])  # query 0 tem 2 negativos, 1 e 2 têm 1
    cfg = LossConfig(mode="hn", temperature=0.05)
    got = info_nce(q, p, n, owner, cfg)
    manual = []
    for i in range(3):
        logits = [float(q[i] @ p[i])] + [float(q[i] @ n[m]) for m in range(4) if owner[m] == i]
        lt = torch.tensor(logits) / 0.05
        manual.append(-torch.log_softmax(lt, 0)[0])
    assert torch.allclose(got, torch.stack(manual).mean(), atol=1e-5)


def test_inbatch_false_negative_mask():
    q = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
    p = F.normalize(torch.tensor([[0.6, 0.8], [0.0, 1.0]]), dim=-1)  # o positivo de q0 é pior que p1 para q0? não
    p_dup = p.clone()
    p_dup[1] = p[0]  # documento repetido: positivo de q1 == positivo de q0
    cfg = LossConfig(mode="inbatch", temperature=1.0, fn_margin=0.1)
    ids = torch.tensor([7, 7])  # mesmo documento
    with_mask = info_nce(q, p_dup, None, torch.empty(0, dtype=torch.long), cfg, pos_ids=ids)
    no_dup_ids = torch.tensor([7, 8])
    without = info_nce(q, p_dup, None, torch.empty(0, dtype=torch.long), cfg, pos_ids=no_dup_ids)
    assert with_mask < without  # a cópia do positivo não é tratada como negativo


def test_mrl_averages_dimensions():
    q, p = _unit(4, 16), _unit(4, 16, seed=3)
    base = contrastive_loss(q, p, None, torch.empty(0, dtype=torch.long), LossConfig(mode="inbatch"))
    mrl = contrastive_loss(q, p, None, torch.empty(0, dtype=torch.long), LossConfig(mode="inbatch", mrl_dims=[4, 8]))
    assert torch.isfinite(mrl) and not torch.allclose(base, mrl)


def test_multipos_loss_matches_manual_and_masks_false_negatives():
    from lumi_embed.train.losses import multipos_loss

    q, d = _unit(2), _unit(5, seed=4)
    mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.bool)   # q0: 2 positivos; q1: 1
    origin = torch.tensor([0, 2])
    got = multipos_loss(q, d, mask, origin, LossConfig(mode="multipos", temperature=0.05, fn_margin=10.0))
    per_q = []
    for i in range(2):
        pos = [j for j in range(5) if mask[i, j]]
        neg = [j for j in range(5) if not mask[i, j]]
        ls = [-torch.log_softmax(torch.tensor([float(q[i] @ d[p])] + [float(q[i] @ d[n]) for n in neg]) / 0.05, 0)[0]
              for p in pos]
        per_q.append(torch.stack(ls).mean())
    assert torch.allclose(got, torch.stack(per_q).mean(), atol=1e-5)
    # um "negativo" muito mais parecido com a query que o original é provável falso negativo: sai da conta
    q2 = F.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    d2 = F.normalize(torch.tensor([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]]), dim=-1)
    m2, o2 = torch.tensor([[True, False, False]]), torch.tensor([0])
    strict = multipos_loss(q2, d2, m2, o2, LossConfig(mode="multipos", temperature=1.0, fn_margin=0.1))
    loose = multipos_loss(q2, d2, m2, o2, LossConfig(mode="multipos", temperature=1.0, fn_margin=10.0))
    assert strict < loose


def test_multipos_control_keeps_only_the_original_and_drops_own_splices():
    from lumi_embed.train.losses import multipos_loss

    q, d = _unit(2), _unit(5, seed=4)
    mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.bool)   # emendas: d1 (q0), d3 (q1)
    origin = torch.tensor([0, 2])
    cfg = LossConfig(mode="multipos", temperature=0.05, fn_margin=10.0, origin_only=True)
    got = multipos_loss(q, d, mask, origin, cfg)
    per_q = []
    for i in range(2):   # InfoNCE comum: o original contra os documentos que não contêm o original da query
        neg = [j for j in range(5) if not mask[i, j]]
        logits = torch.tensor([float(q[i] @ d[origin[i]])] + [float(q[i] @ d[n]) for n in neg]) / 0.05
        per_q.append(-torch.log_softmax(logits, 0)[0])
    assert torch.allclose(got, torch.stack(per_q).mean(), atol=1e-5)
    full = multipos_loss(q, d, mask, origin, LossConfig(mode="multipos", temperature=0.05, fn_margin=10.0))
    assert not torch.allclose(got, full)
    # a emenda da própria query não recebe gradiente; a da outra query (negativo) recebe
    dg = d.clone().requires_grad_(True)
    multipos_loss(q[:1], dg, mask[:1], origin[:1], cfg).backward()
    assert dg.grad[1].abs().sum() == 0 and dg.grad[3].abs().sum() > 0


def test_multipos_batch_marks_every_document_with_the_original():
    # Uma emenda é positiva para todas as queries cujo original ela contém, e negativa para as outras.
    import random

    from lumi_embed.modeling.embedder import EmbedSpec
    from lumi_embed.train.contrastive import MULTIPOS_SEP, multipos_batch, multipos_texts

    spec = EmbedSpec.from_dict({"direction": "C", "pooling": "eos", "max_length": 64})
    docs = ["doc zero", "doc um", "doc dois", "doc tres"]
    a = {"id": "a", "query": "qa", "positive": docs[0], "gold": 0, "windows": [[0, 1], [2, 0], [0, 3, 1]],
         "negatives": [{"text": "neg a"}]}
    b = {"id": "b", "query": "qb", "positive": docs[1], "gold": 1, "windows": [[0, 1], [1, 2]], "negatives": []}
    r = {"id": "r", "query": "qr", "positive": "replay", "negatives": [{"text": "neg r"}]}
    rows = [multipos_texts(x, spec, 1, docs, 3, random.Random(0)) for x in (a, b, r)]
    assert rows[0][2][0] == (docs[0], frozenset([("g", 0)])) and len(rows[0][2]) == 3   # original + 2 sorteadas
    assert len(rows[1][2]) == 3 and len(rows[2][2]) == 1
    qs, dl, mask, origin = multipos_batch(rows)
    col = {t: i for i, t in enumerate(dl)}
    both, only_b = col[MULTIPOS_SEP.join(["doc zero", "doc um"])], col[MULTIPOS_SEP.join(["doc um", "doc dois"])]
    assert qs == ["qa", "qb", "qr"] and mask[0, both] and mask[1, both]
    assert mask[1, only_b] and not mask[0, only_b] and not mask[2, both]
    assert [dl[i] for i in origin] == [docs[0], docs[1], "replay"] and int(mask[2].sum()) == 1
    assert not mask[:, col["neg a"]].any() and len(dl) == len(set(dl))
    assert [len(t) for t in dl] == sorted((len(t) for t in dl), reverse=True)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory, tiny_tok_dir):
    return build_tiny_backbone_dir(tmp_path_factory.mktemp("tiny_train"), tiny_tok_dir)


def test_gradcache_equals_full_batch_backward(tiny_dir):
    texts_q = ["a cidade de rio", "o museu de arte foi", "uma universidade antiga", "estrada de ferro"]
    texts_p = ["rio grande e porto", "museu importante", "escola e universidade", "ferrovia da capital"]
    cfg = LossConfig(mode="inbatch", temperature=0.05)

    def run(use_gc):
        m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
        m.train()
        encs = [m.tokenize(texts_q), m.tokenize(texts_p)]
        owner = torch.empty(0, dtype=torch.long)
        if use_gc:
            gradcache_step(m, encs + [None], lambda lv: contrastive_loss(lv[0], lv[1], None, owner, cfg), chunk=1)
        else:
            q = m(encs[0]["input_ids"], encs[0]["attention_mask"])
            p = m(encs[1]["input_ids"], encs[1]["attention_mask"])
            contrastive_loss(q, p, None, owner, cfg).backward()
        return {n: prm.grad.clone() for n, prm in m.backbone.named_parameters() if prm.grad is not None}

    a, b = run(True), run(False)
    assert a.keys() == b.keys() and len(a) > 10
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-3), k


def _write_set(path, n, seed=0):
    import random

    words = "a cidade rio porto museu arte escola governo estado capital ferrovia guerra paz povo".split()
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        q = " ".join(rng.choice(words) for _ in range(4))
        rows.append({"id": f"x{i}", "task": "retrieval" if i % 3 else "sts", "lang": "pt-BR",
                     "instruction": "Dada uma pergunta, recupere passagens que a respondam",
                     "query": q, "positive": q + " " + " ".join(rng.choice(words) for _ in range(6)),
                     "negatives": [{"text": " ".join(rng.choice(words) for _ in range(8)), "score": 0.3}
                                   for _ in range(4)],
                     "split": "train"})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return rows


def test_hn_micro_batch_does_not_change_gradient(tiny_dir):
    # Com a perda hn, cada query só concorre com o próprio positivo e os próprios negativos: o micro-lote
    # muda a memória, não o gradiente (é o que permite micro-lote 1 na fase de 8k do S-long).
    from lumi_embed.modeling.embedder import EmbedSpec
    from lumi_embed.train.contrastive import _step, example_texts

    rows_raw = _write_set(tiny_dir.parent / "hn_micro" / "x.jsonl", 6, seed=11)
    spec = EmbedSpec.from_dict({"direction": "C", "pooling": "eos", "max_length": 32})
    rows = [example_texts(r, spec, 2) for r in rows_raw]
    m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    grads = {}
    for micro in (1, 2, 6):
        m.zero_grad(set_to_none=True)
        loss = _step(m, rows, LossConfig.from_dict({"mode": "hn", "temperature": 0.05}), micro, spec,
                     torch.device("cpu"))
        grads[micro] = (loss, [p.grad.clone() for p in m.parameters() if p.grad is not None])
    for micro in (2, 6):
        assert abs(grads[micro][0] - grads[1][0]) < 1e-5
        assert all(torch.allclose(a, b, atol=1e-5, rtol=1e-4) for a, b in zip(grads[micro][1], grads[1][1]))


@pytest.mark.parametrize("method,mode", [("lora", "hn"), ("lora", "inbatch"), ("full", "hn")])
def test_train_loop_saves_loadable_embedder(tiny_dir, tmp_path, monkeypatch, method, mode):
    from lumi_embed.train.contrastive import train

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    _write_set(tmp_path / "data/embed/sets/t/train.jsonl", 24)
    dev_rows = _write_set(tmp_path / "data/embed/sets/t/dev.jsonl", 9, seed=5)
    cfg = {
        "seed": 3, "init": str(tiny_dir),
        "model": {"use_hub_kernels": False},
        "embedding": {"direction": "C", "pooling": "eos", "max_length": 32},
        "data": {"train": "sets/t/train.jsonl", "dev": "sets/t/dev.jsonl", "negatives_per_example": 2},
        "loss": {"mode": mode, "temperature": 0.05},
        "train": {"method": method, "lr": 1e-3, "batch_size": 8, "micro_batch": 4, "epochs": 1,
                  "warmup_steps": 1, "eval_every": 2, "lora": TINY_LORA, "gradient_checkpointing": False},
    }
    out = train(cfg, f"T-{method}-{mode}", dev_eval_fn=dev_eval)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["seed"] == 3 and meta["steps"] == 3 and "dev" in meta and meta["git"]["commit"]
    m = LumiEmbedder.from_pretrained(str(out), dtype=torch.float32, use_hub_kernels=False)
    res = dev_eval(m, dev_rows)
    assert 0 <= res["mean_ndcg@10"] <= 1 and set(res["tasks"]) == {"retrieval", "sts"}
    log = [json.loads(x) for x in (out.parent / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 3 and all(torch.isfinite(torch.tensor(r["loss"])) for r in log)
    base = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    assert not torch.allclose(base.encode(["a cidade"]), m.encode(["a cidade"]), atol=1e-4)  # os pesos mudaram


def test_multipos_training_keeps_the_best_dev_step(tiny_dir, tmp_path, monkeypatch):
    # Estágio AnInter em miniatura: exemplos com `gold`/`windows` + replay, perda multipos com GradCache, e o
    # modelo final vindo do melhor passo no dev (keep_best), não do último.
    from lumi_embed.data.anint import windows
    from lumi_embed.train import contrastive as ct

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    sets = tmp_path / "data/embed/sets"
    base_rows = _write_set(sets / "tmp" / "base.jsonl", 12, seed=4)
    golds = [r["positive"] for r in base_rows[:8]]
    (sets / "anint").mkdir(parents=True)
    (sets / "anint/golds.jsonl").write_text("".join(json.dumps({"gold": i, "text": t}) + "\n"
                                                    for i, t in enumerate(golds)))
    wins = windows(8, [1, 2], seed=0)
    rows = [{**r, "id": f"a{i}", "task": "retrieval", "gold": i, "windows": wins[i]}
            for i, r in enumerate(base_rows[:8])] + base_rows[8:]
    (sets / "anint-a").mkdir()
    (sets / "anint-a/train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _write_set(sets / "S2" / "dev.jsonl", 6, seed=5)

    def cfg(keep):
        return {"seed": 2, "init": str(tiny_dir), "model": {"use_hub_kernels": False},
                "embedding": {"direction": "C", "pooling": "eos", "max_length": 64},
                "data": {"train": "sets/anint-a/train.jsonl", "docs": "sets/anint/golds.jsonl",
                         "dev": "sets/S2/dev.jsonl", "negatives_per_example": 2, "positives_per_example": 4},
                "loss": {"mode": "multipos", "temperature": 0.05},
                "train": {"method": "lora", "lr": 1e-3, "batch_size": 4, "micro_batch": 3, "epochs": 1,
                          "warmup_steps": 1, "eval_every": 1, "keep_best": keep, "lora": TINY_LORA,
                          "gradient_checkpointing": False}}

    def fake_dev(scores):  # dev de mentira: a melhor nota fica no passo 1
        it = iter(scores)
        return lambda model, dev: {"mean_ndcg@10": next(it), "tasks": {}}

    best = ct.train(cfg(True), "T-anint-best", dev_eval_fn=fake_dev([0.9, 0.5, 0.4, 0.3]))
    last = ct.train(cfg(False), "T-anint-last", dev_eval_fn=fake_dev([0.9, 0.5, 0.4, 0.3]))
    meta = json.loads((best / "meta.json").read_text())
    assert meta["steps"] == 3 and meta["best_step"] == 1 and (best.parent / "best_adapter.pt").exists()
    log = [json.loads(x) for x in (best.parent / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 3 and all(torch.isfinite(torch.tensor(r["loss"])) for r in log)
    mb = LumiEmbedder.from_pretrained(str(best), dtype=torch.float32, use_hub_kernels=False)
    ml = LumiEmbedder.from_pretrained(str(last), dtype=torch.float32, use_hub_kernels=False)
    base = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    eb, el, e0 = (m.encode(["a cidade e o porto"]) for m in (mb, ml, base))
    assert not torch.allclose(eb, el, atol=1e-5) and not torch.allclose(eb, e0, atol=1e-5)


def test_train_lock_hands_over_between_jobs(tmp_path):
    # Dois jobs no mesmo checkpoint: o que chega depois pede a vez e espera; o que treina vê o pedido, sai e
    # libera. Um lock sem batimento há mais de STALE segundos (job morto) é ignorado.
    import threading
    import time

    from lumi_embed.train.contrastive import TrainLock

    old = TrainLock(tmp_path, poll=0.02)
    old.acquire()
    assert old.holder()["who"] == old.me and not old.handoff_requested()
    new = TrainLock(tmp_path, poll=0.02, wait_max=10)
    t = threading.Thread(target=new.acquire)
    t.start()
    for _ in range(200):  # o job antigo, a cada passo: batimento e checagem do pedido
        old.beat()
        if old.handoff_requested():
            break
        time.sleep(0.01)
    assert old.handoff_requested() and t.is_alive()   # o novo espera enquanto o antigo não libera
    old.release()
    t.join(5)
    assert not t.is_alive() and new.holder()["who"] == new.me and not (tmp_path / "handoff").exists()
    new.release()
    assert new.holder() is None

    dead = TrainLock(tmp_path)
    (tmp_path / "train.lock").write_text(json.dumps({"who": "morto", "t": time.time() - TrainLock.STALE - 1}))
    dead.acquire()                                    # não espera um job morto
    assert dead.holder()["who"] == dead.me


def test_train_saves_state_and_stops_when_another_job_asks(tiny_dir, tmp_path, monkeypatch):
    # O treino em curso, ao ver o pedido de vez, salva o estado e sai sem exportar; o novo job retoma dali.
    from lumi_embed.train import contrastive as ct

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    _write_set(tmp_path / "data/embed/sets/t/train.jsonl", 32)
    cfg = {"seed": 1, "init": str(tiny_dir), "model": {"use_hub_kernels": False},
           "embedding": {"max_length": 32}, "data": {"train": "sets/t/train.jsonl", "negatives_per_example": 1},
           "loss": {"mode": "hn"}, "train": {"method": "lora", "lr": 1e-3, "batch_size": 8, "micro_batch": 8,
                                             "epochs": 1, "warmup_steps": 1, "lora": TINY_LORA,
                                             "gradient_checkpointing": False}}
    monkeypatch.setattr(ct.TrainLock, "handoff_requested", lambda self: True)
    out = ct.train(cfg, "T-handoff")
    assert json.loads((out / "train_state" / "state.json").read_text())["step"] == 1
    assert not (out / "model").exists() and not (out / "train.lock").exists()   # saiu e liberou o lock
    monkeypatch.setattr(ct.TrainLock, "handoff_requested", lambda self: False)
    final = ct.train(cfg, "T-handoff")
    assert json.loads((final / "meta.json").read_text())["steps"] == 4
    assert len((out / "train_log.jsonl").read_text().splitlines()) == 4


def test_train_resumes_from_saved_state(tiny_dir, tmp_path, monkeypatch):
    from lumi_embed.train.contrastive import train

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    _write_set(tmp_path / "data/embed/sets/t/train.jsonl", 32)
    cfg = {"seed": 1, "init": str(tiny_dir), "model": {"use_hub_kernels": False},
           "embedding": {"max_length": 32}, "data": {"train": "sets/t/train.jsonl", "negatives_per_example": 1},
           "loss": {"mode": "hn"}, "train": {"method": "lora", "lr": 1e-3, "batch_size": 8, "micro_batch": 8,
                                             "epochs": 1, "warmup_steps": 1, "lora": TINY_LORA,
                                             "gradient_checkpointing": False}}
    out = train(cfg, "T-resume", max_minutes=0.0)  # salva o estado depois do 1º passo e sai
    assert (out / "train_state" / "state.json").exists() and not (out / "model").exists()
    final = train(cfg, "T-resume")
    assert json.loads((final / "meta.json").read_text())["steps"] == 4
    assert len((out / "train_log.jsonl").read_text().splitlines()) == 4


def test_mntp_exports_bidirectional_embedder(tiny_tok_dir, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lumi_embed.train.mntp import train_mntp

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    tok = AutoTokenizer.from_pretrained(str(tiny_tok_dir))
    lm = AutoModelForCausalLM.from_config(tiny_config(len(tok)), dtype=torch.float32)
    lm.save_pretrained(tmp_path / "lm")
    tok.save_pretrained(tmp_path / "lm")
    (tmp_path / "data/embed/sets/s0").mkdir(parents=True)
    (tmp_path / "data/embed/sets/s0/train.jsonl").write_text(
        "\n".join(json.dumps({"text": "a cidade de rio grande foi capital do estado durante a guerra"}) for _ in range(8)))
    cfg = {"seed": 0, "init": str(tmp_path / "lm"), "model": {"use_hub_kernels": False},
           "embedding": {"direction": "Ba", "pooling": "mean", "max_length": 32},
           "data": {"train": "sets/s0/train.jsonl"}, "mntp": {"mask_ratio": 0.3, "mask_token": "<unk>"},
           "train": {"lr": 1e-3, "batch_size": 4, "max_steps": 2, "lora": TINY_LORA}}
    out = train_mntp(cfg, "B0a-test")
    m = LumiEmbedder.from_pretrained(str(out), dtype=torch.float32, use_hub_kernels=False)
    assert m.spec.direction == "Ba" and m.spec.pooling == "mean"
    assert m.encode(["a cidade"]).shape == (1, 64)


def test_mntp_runs_in_train_mode_and_micro_batch_keeps_the_gradient(tiny_tok_dir, tmp_path, monkeypatch):
    # O B0 estourou a GPU da classe menor no 1º passo: o MNTP rodava com o modelo em modo de avaliação, e o
    # gradient checkpointing do transformers só age em modo de treino. O micro-lote não pode mudar o gradiente.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lumi_embed.train import mntp

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    tok = AutoTokenizer.from_pretrained(str(tiny_tok_dir))
    lm = AutoModelForCausalLM.from_config(tiny_config(len(tok)), dtype=torch.float32)
    lm.save_pretrained(tmp_path / "lm")
    tok.save_pretrained(tmp_path / "lm")
    (tmp_path / "data/embed/sets/s0").mkdir(parents=True)
    words = "a cidade de rio grande foi capital do estado durante a guerra dos farrapos no sul".split()
    (tmp_path / "data/embed/sets/s0/train.jsonl").write_text(
        "\n".join(json.dumps({"text": " ".join(words[: 6 + i])}) for i in range(8)))
    seen, orig = [], mntp.build_masks
    monkeypatch.setattr(mntp, "build_masks", lambda m, e, a: (seen.append(m.training), orig(m, e, a))[1])
    vecs = {}
    for micro in (4, 1):
        cfg = {"seed": 0, "init": str(tmp_path / "lm"), "model": {"use_hub_kernels": False},
               "embedding": {"direction": "Ba", "pooling": "mean", "max_length": 32},
               "data": {"train": "sets/s0/train.jsonl"}, "mntp": {"mask_ratio": 0.3, "mask_token": "<unk>"},
               "train": {"lr": 1e-2, "batch_size": 4, "micro_batch": micro, "max_steps": 3, "lora": TINY_LORA}}
        m = LumiEmbedder.from_pretrained(str(mntp.train_mntp(cfg, f"B0a-m{micro}")), dtype=torch.float32,
                                         use_hub_kernels=False)
        vecs[micro] = m.encode(["a cidade de rio grande", "capital do estado"])
    assert seen and all(seen)                                   # sempre em modo de treino
    assert torch.allclose(vecs[4], vecs[1], atol=1e-5)          # micro-lote 1 = lote inteiro


def test_merges(tiny_tok_dir, tmp_path):
    dirs = []
    for s in range(3):
        d = build_tiny_backbone_dir(tmp_path / f"raw{s}", tiny_tok_dir, seed=s)
        m = LumiEmbedder.from_pretrained(str(d), dtype=torch.float32, use_hub_kernels=False)
        dirs.append(save_embedder(m, tmp_path / f"c{s}", dtype=torch.float32))
    from safetensors.torch import load_file

    w = [load_file(str(d / "model.safetensors")) for d in dirs]
    avg = mg.linear(dirs, tmp_path / "avg")
    got = load_file(str(avg / "model.safetensors"))
    k = "layers.0.mixer.in_proj.weight"
    assert torch.allclose(got[k].float(), ((w[0][k] + w[1][k] + w[2][k]) / 3).bfloat16().float())
    s0 = load_file(str(mg.slerp_merge(dirs[0], dirs[1], 0.0, tmp_path / "s0") / "model.safetensors"))
    assert torch.allclose(s0[k].float(), w[0][k].bfloat16().float())
    b0 = load_file(str(mg.base_interp(dirs[0], dirs[1], 1.0, tmp_path / "b1") / "model.safetensors"))
    assert torch.allclose(b0[k].float(), w[1][k].bfloat16().float())
    m = LumiEmbedder.from_pretrained(str(avg), dtype=torch.float32, use_hub_kernels=False)
    assert m.encode(["a cidade"]).shape == (1, 64)
    assert json.loads((avg / "meta.json").read_text())["method"] == "linear"


def test_slerp_tensor_properties():
    a, b = torch.randn(10, 10), torch.randn(10, 10)
    assert torch.allclose(mg.slerp(0.0, a, b), a, atol=1e-5)
    assert torch.allclose(mg.slerp(1.0, a, b), b, atol=1e-5)
    assert torch.allclose(mg.slerp(0.5, a, a), a, atol=1e-5)  # colineares: cai no linear


def test_borda():
    res = {"A": {"tasks": {"r": {"ndcg@10": 0.5}, "s": {"ndcg@10": 0.9}}},
           "B": {"tasks": {"r": {"ndcg@10": 0.6}, "s": {"ndcg@10": 0.8}}},
           "C": {"tasks": {"r": {"ndcg@10": 0.4}, "s": {"ndcg@10": 0.7}}}}
    assert borda(res) == {"A": 3.0, "B": 3.0, "C": 0.0}


def test_warmup_is_proportional_to_training_length():
    from lumi_embed.train.contrastive import lr_lambda, warmup_steps

    assert warmup_steps({"warmup_ratio": 0.1}, 195) == 20      # S1 na escala reduzida
    assert warmup_steps({"warmup_ratio": 0.1}, 24) == 3        # varredura de LR
    assert warmup_steps({}, 937) == 94                         # padrão 10 %
    assert warmup_steps({"warmup_steps": 50, "warmup_ratio": 0.1}, 195) == 50  # explícito vence
    f = lr_lambda(3, 24)
    assert f(2) == 1.0 and f(0) < f(1) < f(2)                   # a taxa chega ao valor testado


def test_dev_distractors_fixed_and_enlarge_the_pool(tiny_dir, tmp_path):
    # O dev ganha distratores fixos (positivos do treino, nunca do dev), determinísticos e por tarefa.
    from lumi_embed.eval.dev import DISTRACTORS_FILE, dev_distractors, load_dev_set

    sets = tmp_path / "sets"
    train = _write_set(sets / "S1" / "train.jsonl", 60, seed=1)
    _write_set(sets / "S2" / "train.jsonl", 30, seed=2)
    dev_rows = _write_set(sets / "S1" / "dev.jsonl", 9, seed=5)
    # um positivo do dev também aparece no treino: não pode virar distrator
    (sets / "S1" / "train.jsonl").write_text((sets / "S1" / "train.jsonl").read_text()
                                             + json.dumps({**train[0], "id": "dup", "positive": dev_rows[0]["positive"]}) + "\n")
    d = dev_distractors(sets, {"retrieval": 15, "sts": 5})
    assert len(d["retrieval"]) == 15 and len(d["sts"]) == 5
    assert dev_rows[0]["positive"] not in d["retrieval"] + d["sts"]
    first = (sets / DISTRACTORS_FILE).read_text()
    (sets / DISTRACTORS_FILE).unlink()
    dev_distractors(sets, {"retrieval": 15, "sts": 5})
    assert (sets / DISTRACTORS_FILE).read_text() == first          # determinístico

    m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    plain = dev_eval(m, dev_rows)
    hard = dev_eval(m, load_dev_set(sets / "S1" / "dev.jsonl"))
    for task in plain["tasks"]:
        assert hard["tasks"][task]["pool"] > plain["tasks"][task]["pool"]


def test_long_dev_has_own_task_distractors_and_length(tiny_dir, tmp_path):
    # Dev do estágio longo: tarefa retrieval_long, distratores longos próprios (positivos longos do treino,
    # sem o replay curto), documentos codificados com até 8k tokens; o dev curto não muda.
    from lumi_embed.eval import dev as devmod

    sets = tmp_path / "sets"
    _write_set(sets / "S2" / "train.jsonl", 30, seed=2)
    short_dev = _write_set(sets / "S2" / "dev.jsonl", 6, seed=5)
    longs = _write_set(sets / "long" / "train.jsonl", 20, seed=7)
    rows = [{**r, "source": {"long": i % 4 != 0}} for i, r in enumerate(longs)]   # 1 em 4 = replay curto
    (sets / "long" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ldev = _write_set(sets / "long" / "dev.jsonl", 4, seed=9)
    (sets / "long" / "dev.jsonl").write_text("\n".join(json.dumps({**r, "task": devmod.LONG_TASK}) for r in ldev) + "\n")
    d = devmod.load_dev_set([sets / "S2" / "dev.jsonl", sets / "long" / "dev.jsonl"])
    assert len(d.rows) == len(short_dev) + len(ldev)
    longd = d.distractors[devmod.LONG_TASK]
    assert set(longd) <= {r["positive"] for r in rows if r["source"]["long"]} and len(longd) == 15
    assert (sets / devmod.LONG_DISTRACTORS_FILE).exists() and (sets / devmod.DISTRACTORS_FILE).exists()

    m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    seen = []
    enc = m.encode
    m.encode = lambda texts, **kw: (seen.append(kw.get("max_length")), enc(texts, **kw))[1]
    res = dev_eval(m, d)
    assert devmod.LONG_TASK in res["tasks"] and "retrieval" in res["tasks"]
    assert devmod.LONG_MAX_LENGTH in seen


def test_long_stage_then_merge_with_short_and_long_dev(tiny_dir, tmp_path, monkeypatch):
    # Bloco de contexto longo em miniatura: treino com currículo de comprimento e dev curto + longo a partir
    # de um checkpoint (ckpt:lumi-emb), depois o merge M-L (dev em lista, sem âncora) e o spec do longo.
    from lumi_embed.eval import dev as devmod
    from lumi_embed.merge.run import run_merge_grid
    from lumi_embed.train.contrastive import train
    from lumi_embed.utils import ckpt_dir

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    sets = tmp_path / "data/embed/sets"
    _write_set(sets / "S2" / "train.jsonl", 20, seed=2)
    _write_set(sets / "S2" / "dev.jsonl", 6, seed=5)
    rows = _write_set(sets / "long" / "train.jsonl", 16, seed=7)
    (sets / "long" / "train.jsonl").write_text("\n".join(
        json.dumps({**r, "source": {"long": True}, "positive": r["positive"] * 6}) for r in rows) + "\n")
    ldev = _write_set(sets / "long" / "dev.jsonl", 4, seed=9)
    (sets / "long" / "dev.jsonl").write_text("\n".join(
        json.dumps({**r, "task": devmod.LONG_TASK, "positive": r["positive"] * 6}) for r in ldev) + "\n")
    base = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    save_embedder(base, ckpt_dir("lumi-emb") / "model", meta={"seed": 0}, dtype=torch.float32)

    cfg = {
        "seed": 3, "init": "ckpt:lumi-emb", "model": {"use_hub_kernels": False},
        "embedding": {"direction": "C", "pooling": "eos", "max_length": 8192},
        "data": {"train": "sets/long/train.jsonl", "dev": ["sets/S2/dev.jsonl", "sets/long/dev.jsonl"],
                 "negatives_per_example": 2},
        "loss": {"mode": "hn", "temperature": 0.05},
        "train": {"method": "lora", "lr": 1e-3, "batch_size": 8, "micro_batch": 2, "epochs": 1, "warmup_steps": 1,
                  "eval_every": 1, "lora": TINY_LORA, "gradient_checkpointing": False,
                  "length_schedule": [[0.0, 16], [0.5, 64, 1]]},
    }
    import lumi_embed.train.contrastive as ct

    phases, real_step = [], ct._step
    monkeypatch.setattr(ct, "_step", lambda m, rows, lc, micro, spec, dev: (
        phases.append((spec.max_length, micro)), real_step(m, rows, lc, micro, spec, dev))[1])
    out = train(cfg, "C3-long", dev_eval_fn=dev_eval)
    assert phases == [(16, 2), (64, 1)]   # 2 passos; o terceiro item da fase troca o micro-lote
    log = [json.loads(x) for x in (out.parent / "train_log.jsonl").read_text().splitlines()]
    assert all(devmod.LONG_TASK in r["dev"]["tasks"] and "retrieval" in r["dev"]["tasks"] for r in log)
    assert json.loads((out / "lumi_embed.json").read_text())["max_length"] == 8192

    rep = run_merge_grid({"name": "M-L", "candidates": ["C3-long", "lumi-emb"],
                          "slerp_pairs": [["C3-long", "lumi-emb"]], "slerp_t": [0.5],
                          "dev": ["sets/S2/dev.jsonl", "sets/long/dev.jsonl"]})
    assert set(rep["dev"]) == {"C3-long", "lumi-emb", "M-L-avg", "M-L-slerp-C3-long-lumi-emb-t0.5"}
    assert all(devmod.LONG_TASK in r["tasks"] for r in rep["dev"].values())
    spec = json.loads((ckpt_dir("M-L") / "model" / "lumi_embed.json").read_text())
    assert spec["max_length"] == 8192   # o spec do resultado vem do primeiro candidato (o longo)
    sel = ckpt_dir(rep["selected"]) / "model"   # o escolhido entra por hard links; o meta.json é copiado
    assert all((ckpt_dir("M-L") / "model" / f.name).stat().st_ino == f.stat().st_ino for f in sel.glob("*.safetensors"))
    assert (ckpt_dir("M-L") / "model" / "meta.json").stat().st_ino != (sel / "meta.json").stat().st_ino
    assert json.loads((ckpt_dir("M-L") / "model" / "meta.json").read_text())["selected"] == rep["selected"]
    assert "selected" not in json.loads((sel / "meta.json").read_text())


def test_dither_keeps_the_interpolation_unbiased_in_bf16():
    # Pesos que diferem por um passo do bf16: o arredondamento comum devolveria um dos dois modelos.
    from lumi_embed.merge.merge import dither

    a = torch.full((200_000,), 0.02, dtype=torch.bfloat16).float()
    for sign in (1, -1):
        step = torch.nextafter(a[:1].to(torch.bfloat16), torch.tensor([1.0], dtype=torch.bfloat16)).float() - a[:1]
        x, b = sign * a, sign * (a + step)
        out = dither(x + 0.25 * (b - x), "camada")
        assert out.dtype == torch.bfloat16 and set(out.float().tolist()) == {x[0].item(), b[0].item()}
        assert abs((out.float() == b).float().mean().item() - 0.25) < 0.01
        assert torch.equal(out, dither(x + 0.25 * (b - x), "camada"))          # determinístico
        assert torch.equal(dither(x, "camada").float(), x)                      # peso igual nos dois: intacto


def test_interp_merge_selects_by_needle_without_losing_the_hard_dev(tiny_dir, tmp_path, monkeypatch):
    # Regra do M-A: ganhar na agulha sem perder no dev difícil. O modelo de referência só é avaliado.
    from lumi_embed.eval import dev as devmod
    from lumi_embed.merge.run import pick_guarded, run_merge_grid
    from lumi_embed.utils import ckpt_dir

    def sc(hard, needle):
        return {"tasks": {"hard_wiki": {"ndcg@10": hard}, "needle_2k": {"ndcg@10": needle}}}

    rule = {"target": "needle_", "guard": "hard_", "ref": "R", "limit": "L", "fraction": 0.2}
    s = {"R": sc(0.80, 0.5), "L": sc(0.70, 0.9), "x": sc(0.79, 0.6), "y": sc(0.785, 0.7), "z": sc(0.75, 0.8)}
    assert pick_guarded(s, ["x", "y", "z"], rule) == ("y", True)        # z passa da guarda (0,78)
    assert pick_guarded(s, ["z"], rule) == ("z", False)                 # nenhuma elegível: fica marcada
    assert pick_guarded({**s, "w": sc(0.81, 0.4)}, ["w", "z"], rule) == ("w", False)  # não ganha na agulha

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    seen = []
    real = LumiEmbedder.encode
    monkeypatch.setattr(LumiEmbedder, "encode", lambda self, texts, **kw: (
        seen.append(kw.get("max_length")), real(self, texts, **kw))[1])
    for i, c in enumerate(("R", "A", "B")):
        m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
        for p in m.parameters():
            p.data += 0.01 * i
        save_embedder(m, ckpt_dir(c) / "model", meta={"seed": 0}, dtype=torch.float32)
    for name, tasks in (("hard", ["hard_wiki"]), ("needle", ["needle_2k"])):
        f = tmp_path / "data/embed/sets" / name / "dev.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"task": t, "query": f"pergunta {i}", "positive": f"texto número {i}",
                                         "negatives": [{"text": f"outro {i}"}]}) + "\n" for t in tasks for i in range(4)))
    rep = run_merge_grid({"name": "M-A", "candidates": ["A", "B"], "refs": ["R"], "avg": False,
                          "interp_pairs": [["A", "B"]], "interp_t": [0.5], "dev": ["sets/hard/dev.jsonl", "sets/needle/dev.jsonl"],
                          "select": {**rule, "ref": "R", "limit": "B"}})
    assert set(rep["dev"]) == {"R", "A", "B", "M-A-interp-A-B-t0.5"} and rep["selected"] == "M-A-interp-A-B-t0.5"
    assert isinstance(rep["eligible"], bool) and rep["best_individual"] in ("A", "B")
    assert (ckpt_dir("M-A") / "model" / "lumi_embed.json").exists()
    assert devmod.HARD_MAX_LENGTH in seen and devmod.LONG_MAX_LENGTH in seen


def test_merge_fails_early_without_disk_space(tiny_dir, tmp_path, monkeypatch):
    # Disco cheio: o merge M-L caiu no fim, depois de 1h29m. Agora falha antes de gravar qualquer versão.
    import collections

    import lumi_embed.utils as ut
    from lumi_embed.merge.run import run_merge_grid
    from lumi_embed.utils import EmbedError, ckpt_dir

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    base = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    for c in ("A", "B"):
        save_embedder(base, ckpt_dir(c) / "model", meta={"seed": 0}, dtype=torch.float32)
    Usage = collections.namedtuple("Usage", "total used free")
    monkeypatch.setattr(ut.shutil, "disk_usage", lambda p: Usage(10**12, 10**12 - 1000, 1000))
    with pytest.raises(EmbedError, match="Sem espaço em disco"):
        run_merge_grid({"name": "M-X", "candidates": ["A", "B"], "slerp_pairs": [["A", "B"]], "slerp_t": [0.5],
                        "dev": ["sets/S2/dev.jsonl"]})
    assert not ckpt_dir("M-X-avg").exists() and not ckpt_dir("M-X").exists()


def test_needle_dev_is_encoded_as_long_and_dev_check_writes_results(tiny_dir, tmp_path, monkeypatch):
    # Tarefas de agulha (needle_*) são codificadas com até 8k tokens, como o retrieval_long. O comando `dev`
    # avalia checkpoints prontos e grava results/embed/dev/<tag>/<ckpt>.json, lido por jobs/embed/dev_scores.py.
    import os
    import shutil
    import subprocess
    import sys

    from lumi_embed.data.needle import LENGTHS, PREFIX
    from lumi_embed.eval import dev as devmod
    from lumi_embed.utils import ckpt_dir

    assert PREFIX == devmod.NEEDLE_PREFIX and all(devmod.is_long_task(t) for t in LENGTHS)
    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    rows = [{"task": t, "query": f"pergunta {i}", "positive": f"fundo comum. agulha número {i}. fundo comum.",
             "negatives": [{"text": "fundo comum. fundo comum."}]} for t in ("needle_2k", "needle_8k") for i in range(3)]
    sets = tmp_path / "data/embed/sets/needle"
    sets.mkdir(parents=True)
    (sets / "dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    base = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, use_hub_kernels=False)
    save_embedder(base, ckpt_dir("A") / "model", meta={"seed": 0}, dtype=torch.float32)
    seen = []
    enc = LumiEmbedder.encode
    monkeypatch.setattr(LumiEmbedder, "encode", lambda self, texts, **kw: (seen.append(kw.get("max_length")),
                                                                          enc(self, texts, **kw))[1])
    out = devmod.run_dev_check(["A"], ["sets/needle/dev.jsonl"])
    assert out["A"]["tasks"]["needle_2k"]["pool"] == 4 and devmod.LONG_MAX_LENGTH in seen
    saved = json.loads((tmp_path / "results/embed/dev/needle/A.json").read_text())
    assert saved["ckpt"] == "A" and set(saved["tasks"]) == {"needle_2k", "needle_8k"}
    # Variante de pooling (estudo de pooling): pesos do A, pooling trocado só na inferência
    pools = []
    monkeypatch.setattr(LumiEmbedder, "encode", lambda self, texts, **kw: (pools.append(self.spec.pooling),
                                                                          enc(self, texts, **kw))[1])
    devmod.run_dev_check(["A@chunk"], ["sets/needle/dev.jsonl"], tag="pooling")
    assert set(pools) == {"chunk"} and (tmp_path / "results/embed/dev/pooling/A@chunk.json").exists()

    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "jobs/embed").mkdir(parents=True)
    shutil.copy(repo / "jobs/embed/dev_scores.py", tmp_path / "jobs/embed/dev_scores.py")
    shown = subprocess.run([sys.executable, str(tmp_path / "jobs/embed/dev_scores.py")], capture_output=True,
                           text=True, encoding="utf-8", check=True,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout
    assert "needle_2k (n=3, pool=4)" in shown and shown.count("\n   A ") == 2   # nDCG@10 e R@10


def test_merge_wins_breaks_mean_ties_with_borda():
    # Regra da release: média no dev; no empate, o Borda (como dentro de cada grupo); empate nos dois: o merge.
    from lumi_embed.merge.run import merge_wins

    s = {"m": {"mean_ndcg@10": 0.9756}, "i": {"mean_ndcg@10": 0.9756}, "w": {"mean_ndcg@10": 0.9779}}
    assert not merge_wins(s, {"m": 7.5, "i": 8.5}, "m", "i")   # o caso do M-L contra o C3-long
    assert merge_wins(s, {"m": 8.5, "i": 8.5}, "m", "i")
    assert merge_wins(s, {"w": 0.0, "i": 8.5}, "w", "i")       # média maior: o Borda não entra


def test_choose_release_recomputes_the_rule_from_the_report_scores(tmp_path):
    # O merge_report.json do M-L gravou a regra antiga (empate na média = merge). O choose_release.py recalcula
    # pela regra atual, a partir das notas e dos votos, e o lumi-emb-long passa a ser o C3-long.
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "jobs/embed").mkdir(parents=True)
    shutil.copy(repo / "jobs/embed/choose_release.py", tmp_path / "jobs/embed/choose_release.py")
    ck = tmp_path / "checkpoints"
    for n in ("C3-long", "M-L"):
        (ck / n / "model").mkdir(parents=True)
        (ck / n / "model" / "config.json").write_text("{}")
        (ck / n / "model" / "meta.json").write_text(json.dumps({"origem": n}))
    var = "M-L-slerp-C3-long-lumi-emb-t0.25"
    (ck / "M-L" / "merge_report.json").write_text(json.dumps({
        "selected": var, "best_individual": "C3-long", "merge_beats_best_individual_on_dev": True,
        "dev": {var: {"mean_ndcg@10": 0.9756}, "C3-long": {"mean_ndcg@10": 0.9756}},
        "borda": {var: 7.5, "C3-long": 8.5}}))
    out = subprocess.run([sys.executable, str(tmp_path / "jobs/embed/choose_release.py"), "M-L", "lumi-emb-long"],
                         capture_output=True, text=True, check=True).stdout
    assert out.startswith("lumi-emb-long = C3-long\n")
    choice = json.loads((ck / "lumi-emb-long" / "choice.json").read_text())
    assert choice["source"] == "C3-long" and choice["dev_borda"] == {"merge": 7.5, "best_individual": 8.5}
    meta = json.loads((ck / "lumi-emb-long" / "model" / "meta.json").read_text())
    assert meta["origem"] == "C3-long" and meta["release"]["source"] == "C3-long"


def test_choose_release_promotes_a_trained_checkpoint(tmp_path):
    # Sem merge (estágio AnInter): a pasta da release aponta para o checkpoint e o choice.json grava a regra.
    import os
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "jobs/embed").mkdir(parents=True)
    shutil.copy(repo / "jobs/embed/choose_release.py", tmp_path / "jobs/embed/choose_release.py")
    ck = tmp_path / "checkpoints" / "C4-anint-b"
    (ck / "model").mkdir(parents=True)
    (ck / "model" / "config.json").write_text("{}")
    (ck / "model" / "meta.json").write_text("{}")
    (ck / "summary.json").write_text(json.dumps({"dev": {"mean_ndcg@10": 0.9}, "best_step": 300}))
    out = subprocess.run([sys.executable, str(tmp_path / "jobs/embed/choose_release.py"), "--checkpoint", "C4-anint-b",
                          "lumi-emb-long"], capture_output=True, text=True, encoding="utf-8", check=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout
    assert out.startswith("lumi-emb-long = C4-anint-b (checkpoint promovido")
    choice = json.loads((tmp_path / "checkpoints/lumi-emb-long/choice.json").read_text(encoding="utf-8"))
    assert choice["source"] == "C4-anint-b" and choice["merge"] is None and "AnInter" in choice["rule"]
    assert choice["best_step"] == 300 and choice["dev_mean_ndcg@10"] == {"source": 0.9}
    meta = json.loads((tmp_path / "checkpoints/lumi-emb-long/model/meta.json").read_text(encoding="utf-8"))
    assert meta["release"]["source"] == "C4-anint-b"


def test_prune_merge_removes_only_discarded_variants(tmp_path):
    # jobs/embed/prune_merge.py: apaga as versões da grade (a escolhida só se o merge tem os mesmos pesos),
    # nunca candidatos, o merge ou releases; sem --apply, só mostra.
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "jobs/embed").mkdir(parents=True)
    shutil.copy(repo / "jobs/embed/prune_merge.py", tmp_path / "jobs/embed/prune_merge.py")
    ck = tmp_path / "checkpoints"

    def model(name, data=b"x" * 100):
        (ck / name / "model").mkdir(parents=True)
        (ck / name / "model" / "model.safetensors").write_bytes(data)
        (ck / name / "model" / "config.json").write_text("{}")

    for n in ("A", "B", "M-X-avg", "M-X-slerp-A-B-t0.5", "M-X", "lumi-emb-x"):
        model(n)
    model("M-Y-avg"), model("M-Y-slerp-A-B-t0.5"), model("M-Y", b"y" * 50)  # M-Y: merge com pesos diferentes
    for m in ("M-X", "M-Y"):
        dev = {v: {"mean_ndcg@10": 0.9} for v in ("A", "B", f"{m}-avg", f"{m}-slerp-A-B-t0.5")}
        (ck / m / "merge_report.json").write_text(json.dumps({"selected": f"{m}-slerp-A-B-t0.5", "dev": dev}))

    def run(*args):
        return subprocess.run([sys.executable, str(tmp_path / "jobs/embed/prune_merge.py"), *args],
                              capture_output=True, text=True, check=True).stdout

    out = run("M-X", "M-Y")
    assert "seria apagada" in out and (ck / "M-X-avg").exists() and not (ck / "M-X" / "pruned.json").exists()
    run("M-X", "M-Y", "--apply")
    assert not (ck / "M-X-avg").exists() and not (ck / "M-X-slerp-A-B-t0.5").exists()
    assert not (ck / "M-Y-avg").exists() and (ck / "M-Y-slerp-A-B-t0.5").exists()   # pesos diferentes: mantida
    assert all((ck / n / "model" / "model.safetensors").exists() for n in ("A", "B", "M-X", "M-Y", "lumi-emb-x"))
    assert json.loads((ck / "M-X" / "pruned.json").read_text())[0]["removed"] == ["M-X-avg", "M-X-slerp-A-B-t0.5"]
