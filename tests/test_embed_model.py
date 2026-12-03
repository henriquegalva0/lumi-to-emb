"""Verificações obrigatórias por checkpoint (seção 3.6 do plano), num NemotronH minúsculo.

T1 invariância a padding e a lote · T2 causalidade por trilho · T3 posição do pooling
· T4 salvar e recarregar (lumi_embed e Sentence-Transformers).
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")  # só no ambiente de treino (requirements-embed.txt)

import torch.nn.functional as F  # noqa: E402

from embed_fixtures import build_tiny_backbone_dir  # noqa: E402
from lumi_embed.modeling.embedder import EmbedSpec, LumiEmbedder  # noqa: E402
from lumi_embed.modeling.export import save_embedder  # noqa: E402

TEXTS = [
    "A cidade foi fundada no primeiro século e tem uma universidade antiga.",
    "Rio.",
    "O governo da província construiu uma ferrovia entre a capital e o porto durante a década.",
    "Museu de arte.",
]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory, tiny_tok_dir):
    return build_tiny_backbone_dir(tmp_path_factory.mktemp("tiny_lumi"), tiny_tok_dir)


def load(tiny_dir, **spec):
    return LumiEmbedder.from_pretrained(str(tiny_dir), spec=spec, dtype=torch.float32, use_hub_kernels=False).eval()


@pytest.mark.parametrize("direction,pooling", [("C", "eos"), ("Ba", "mean"), ("Bf", "mean"), ("Ba", "eos")])
def test_T1_padding_and_batch_invariance(tiny_dir, direction, pooling):
    m = load(tiny_dir, direction=direction, pooling=pooling)
    alone = torch.cat([m.encode([t]) for t in TEXTS])
    batched = m.encode(TEXTS, batch_size=4)
    shuffled = m.encode(TEXTS[::-1], batch_size=3).flip(0)
    for other in (batched, shuffled):
        cos = F.cosine_similarity(alone, other, dim=-1)
        assert cos.min() >= 0.9999, (direction, cos)
    assert m.tokenizer.padding_side == "right"


def test_eos_is_appended_even_when_truncated(tiny_dir):
    m = load(tiny_dir)
    enc = m.tokenize(["palavra " * 200], max_length=16)
    assert enc["input_ids"].shape[1] == 16
    assert enc["input_ids"][0, -1].item() == m.tokenizer.convert_tokens_to_ids("</s>")


def _states(m, ids):
    mask = torch.ones_like(ids)
    out = m.hidden_states(ids, mask, output_hidden_states=True)
    return out.hidden_states


@pytest.mark.parametrize("direction", ["C", "Ba", "Bf"])
def test_T2_causality(tiny_dir, direction):
    m = load(tiny_dir, direction=direction)
    ids = m.tokenize([TEXTS[0]])["input_ids"]
    ids2 = ids.clone()
    ids2[0, -2] = (ids2[0, -2] + 7) % len(m.tokenizer)  # troca o último token antes do EOS
    a, b = _states(m, ids), _states(m, ids2)
    prefix = slice(0, ids.shape[1] - 2)
    layer_types = [layer.block_type for layer in m.backbone.layers]
    # hidden_states[i] = saída da camada i-1 (0 = embeddings); a última entrada passa pela norm_f
    changed = [not torch.allclose(x[0, prefix], y[0, prefix], atol=1e-6) for x, y in zip(a, b)]
    if direction == "C":
        assert not any(changed)
    elif direction == "Ba":
        first_attn = layer_types.index("full_attention") + 1
        assert not any(changed[:first_attn]) and changed[first_attn]
    else:  # Bf: muda já na primeira camada Mamba
        assert changed[1]


@pytest.mark.parametrize("pooling", ["eos", "mean"])
def test_T3_pooling_position(tiny_dir, pooling):
    m = load(tiny_dir, pooling=pooling)
    enc = m.tokenize(TEXTS)
    with torch.no_grad():
        h = m.hidden_states(enc["input_ids"], enc["attention_mask"]).last_hidden_state
        got = m(enc["input_ids"], enc["attention_mask"])
    mask = enc["attention_mask"]
    manual = []
    for i in range(len(TEXTS)):
        n = int(mask[i].sum())
        manual.append(h[i, n - 1] if pooling == "eos" else h[i, :n].mean(0))
    manual = F.normalize(torch.stack(manual).float(), dim=-1)
    assert torch.allclose(got, manual, atol=1e-5)


LONG = ("O conselho aprovou a reforma do porto depois de dois anos de debate. " * 6
        + "A agulha: o farol foi pintado de verde em 1932. " + "Os pescadores voltaram cedo por causa do vento. " * 6)


@pytest.mark.parametrize("pooling", ["chunk", "multi_eos"])
def test_segmented_pooling_keeps_short_texts_identical_to_eos(tiny_dir, pooling):
    # Estudo de pooling: textos de até chunk_tokens tokens (com o EOS) dão exatamente o embedding do EOS.
    eos = load(tiny_dir).encode(TEXTS, instruction="Recupere passagens")
    seg = load(tiny_dir, pooling=pooling, chunk_tokens=512).encode(TEXTS, instruction="Recupere passagens")
    assert torch.allclose(seg, eos, atol=1e-5)
    long_eos = load(tiny_dir).encode([LONG], max_length=256)
    long_seg = load(tiny_dir, pooling=pooling, chunk_tokens=16).encode([LONG], max_length=256)
    assert F.cosine_similarity(long_eos, long_seg).item() < 0.9999   # texto longo: outro embedding


def test_chunk_pooling_is_the_length_weighted_mean_of_block_embeddings(tiny_dir):
    m = load(tiny_dir, pooling="chunk", chunk_tokens=16)
    ids = m.tokenizer([LONG], truncation=True, max_length=256)["input_ids"][0]
    segs = m._segments(ids)
    assert len(segs) > 2 and all(len(s) <= 16 and s[-1] == ids[-1] for s in segs)
    assert [t for s in segs for t in s[:-1]] == ids[:-1]                   # nada se perde entre os blocos
    eos = load(tiny_dir)
    with torch.no_grad():
        blocks = [eos(torch.tensor([s]), torch.ones(1, len(s), dtype=torch.long))[0] for s in segs]
    manual = F.normalize(sum(len(s) * F.normalize(b, dim=-1) for s, b in zip(segs, blocks)), dim=-1)
    got = m.encode([LONG], max_length=256)[0]
    assert torch.allclose(got, manual, atol=1e-5)
    two = m.encode([LONG, TEXTS[0]], batch_size=1, max_length=256)       # lotes pequenos: mesmo resultado
    assert torch.allclose(two[0], got, atol=1e-5)


def test_multi_eos_pooling_averages_prefix_states(tiny_dir):
    # Uma passada só, com EOS depois de cada bloco. Num modelo causal, o estado no 1º EOS é o embedding do
    # 1º bloco sozinho; a média dos estados nos EOS é o embedding final.
    m = load(tiny_dir, pooling="multi_eos", chunk_tokens=16)
    ids = m.tokenizer([LONG], truncation=True, max_length=256)["input_ids"][0]
    segs = m._segments(ids)
    seq = [t for s in segs for t in s]
    pos = [int(p) for p in torch.tensor([len(s) for s in segs]).cumsum(0) - 1]
    with torch.no_grad():
        h = m.hidden_states(torch.tensor([seq]), torch.ones(1, len(seq), dtype=torch.long)).last_hidden_state[0]
        first = load(tiny_dir)(torch.tensor([segs[0]]), torch.ones(1, len(segs[0]), dtype=torch.long))[0]
    assert torch.allclose(F.normalize(h[pos[0]], dim=-1), first, atol=1e-5)
    manual = F.normalize(F.normalize(h[pos], dim=-1).mean(0), dim=-1)
    assert torch.allclose(m.encode([LONG], max_length=256)[0], manual, atol=1e-5)
    with pytest.raises(ValueError, match="só existe na inferência"):   # o forward não faz blocos
        m(torch.tensor([seq]), torch.ones(1, len(seq), dtype=torch.long))


@pytest.mark.parametrize("pooling", ["eos", "chunk", "multi_eos"])
def test_segmented_batches_stay_within_the_eos_token_peak(tiny_dir, monkeypatch, pooling):
    # Com o max_length de 8192 do C3-long, o lote não pode crescer até batch_size × 8192 tokens com textos
    # curtos (o dev do pooling caiu com acesso ilegal à memória no kernel do Mamba): o teto é o pico do EOS.
    m = load(tiny_dir, pooling=pooling, chunk_tokens=512, max_length=8192)
    texts = TEXTS * 10
    longest = max(len(x) for x in m.tokenizer(texts)["input_ids"])
    shapes, orig = [], m.hidden_states
    monkeypatch.setattr(m, "hidden_states", lambda ids, mask, **kw: shapes.append(tuple(ids.shape)) or orig(ids, mask, **kw))
    got = m.encode(texts, batch_size=4)
    assert shapes and max(r * w for r, w in shapes) <= 4 * longest, shapes
    assert torch.allclose(got, load(tiny_dir, max_length=8192).encode(texts, batch_size=4), atol=1e-5)


def test_pooling_variant_ids_use_the_base_weights():
    from lumi_embed.eval.names import split_variant

    assert split_variant("C3-long") == ("C3-long", {})
    assert split_variant("C3-long@chunk") == ("C3-long", {"pooling": "chunk"})
    assert split_variant("C3-long@multi_eos1024") == ("C3-long", {"pooling": "multi_eos", "chunk_tokens": 1024})
    assert split_variant("C3-long@mean") == ("C3-long", {"pooling": "mean"})
    assert split_variant("M-L2-slerp@0.5") == ("M-L2-slerp@0.5", {})


def test_T4_roundtrip_lumi_and_sentence_transformers(tiny_dir, tmp_path):
    m = load(tiny_dir)
    ref = m.encode(TEXTS)
    out = save_embedder(m, tmp_path / "ckpt", meta={"seed": 0}, dtype=torch.float32)
    again = LumiEmbedder.from_pretrained(str(out), dtype=torch.float32, use_hub_kernels=False)
    assert again.spec.direction == "C" and again.spec.pooling == "eos"
    assert torch.allclose(again.encode(TEXTS), ref, atol=1e-5)

    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(str(out), device="cpu", model_kwargs={"dtype": torch.float32})
    st_emb = torch.tensor(st.encode(TEXTS, convert_to_numpy=True, batch_size=4))
    assert F.cosine_similarity(st_emb, ref, dim=-1).min() >= 0.9999
    q = st.encode(["o que é inflação?"], prompt_name="query", convert_to_tensor=True).cpu()
    ours = again.encode(["o que é inflação?"], instruction="Dada uma pergunta, recupere passagens que a respondam")
    assert F.cosine_similarity(q.float(), ours, dim=-1).item() >= 0.9999


def test_kernel_probe_counts_torch_scan_and_fails_loudly(tiny_dir, monkeypatch):
    # Na CPU não há kernels Mamba-2: o scan em PyTorch puro roda em inferência e em treino, e a
    # verificação tem de falhar (em vez de seguir em silêncio), salvo com LUMI_ALLOW_TORCH_MAMBA=1.
    from lumi_embed.modeling import kernels
    from lumi_embed.utils import EmbedError

    m = load(tiny_dir)
    m.backbone.train(False)
    probe = kernels.probe_mamba_path(m.backbone, seq_len=16)
    assert probe["torch_scan_calls_eval"] > 0 and probe["torch_scan_calls_train"] > 0
    assert m.backbone.training is False  # modo original restaurado
    import transformers.models.nemotron_h.modeling_nemotron_h as mh
    assert mh.segment_sum.__name__ == "segment_sum"  # função original restaurada

    monkeypatch.setattr(kernels, "enable_hub_kernels", lambda model: None)
    monkeypatch.delenv(kernels.ALLOW_ENV, raising=False)
    with pytest.raises(EmbedError, match="inativos"):
        kernels.ensure_hub_kernels(m.backbone)
    monkeypatch.setenv(kernels.ALLOW_ENV, "1")
    res = kernels.ensure_hub_kernels(m.backbone)
    assert res["active"] is False and res["torch_scan_calls_train"] > 0

    def broken(model):
        raise ImportError("Kernel module `mamba_ssm` requires Python dependency `einops`")

    monkeypatch.setattr(kernels, "enable_hub_kernels", broken)
    res = kernels.ensure_hub_kernels(m.backbone)
    assert "einops" in res["problem"]


def test_cpu_load_skips_hub_kernels(tiny_dir):
    # Na CPU (testes, exportação) a verificação não roda e o modelo registra que não usou kernels.
    m = LumiEmbedder.from_pretrained(str(tiny_dir), dtype=torch.float32, device="cpu")
    assert m.kernel_info is None


def _fake_hub(repo_dir, extra_files=()):
    import types

    files = [str(p.relative_to(repo_dir)) for p in repo_dir.rglob("*") if p.is_file()] + list(extra_files)
    return types.SimpleNamespace(
        list_repo_refs=lambda repo, repo_type=None: types.SimpleNamespace(branches=[types.SimpleNamespace(name="main")]),
        list_repo_files=lambda repo, revision=None, repo_type=None: files,
    )


def test_hubcheck_runs_card_snippets_against_published_model(tiny_dir, tmp_path, monkeypatch):
    # O "repositório" é o próprio checkpoint salvo: os trechos do card (ST e Transformers) têm de
    # carregá-lo e dar os mesmos embeddings do LumiEmbedder local.
    import json

    from lumi_embed import hubcheck

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    out = save_embedder(load(tiny_dir), tmp_path / "pub", meta={"seed": 0}, dtype=torch.float32)
    from lumi_embed.utils import EmbedError

    monkeypatch.setattr(hubcheck, "MIN_COS", 0.98)  # modelo minúsculo em bf16 na CPU
    # Modelo aleatório: carrega e bate com o local, mas não tem como acertar a checagem semântica.
    with pytest.raises(EmbedError, match="sanity"):
        hubcheck.run_hubcheck({"hub": {"repo": str(out)}}, local=str(out), device="cpu", api=_fake_hub(out))
    res = json.loads((tmp_path / "results/embed/hubcheck.json").read_text())
    c = res["checks"]
    assert c["branches"] and c["sentence_transformers"] and c["transformers"] and c["kernels"] is None
    assert c["sanity"] is False and res["sentence_transformers"]["max_seq_length"] == 512
    assert res["sentence_transformers"]["cos_query"] >= 0.98 and res["transformers"]["cos_query"] >= 0.98


def test_hubcheck_uses_release_from_config_and_its_max_length(tiny_dir, tmp_path, monkeypatch):
    # O main tem o modelo de hub.release (lumi-emb-long, 8k): o hubcheck compara com ele, e o
    # max_seq_length esperado do Sentence-Transformers é o do checkpoint local, não 512 fixo.
    import json

    from lumi_embed import hubcheck
    from lumi_embed.utils import EmbedError

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    out = save_embedder(load(tiny_dir), tmp_path / "checkpoints" / "lumi-emb-long" / "model", meta={"seed": 0},
                        dtype=torch.float32)
    st = out / "sentence_bert_config.json"
    st.write_text(json.dumps({**json.loads(st.read_text()), "max_seq_length": 8192}))
    monkeypatch.setattr(hubcheck, "MIN_COS", 0.98)
    with pytest.raises(EmbedError, match="sanity"):
        hubcheck.run_hubcheck({"hub": {"repo": str(out), "release": "lumi-emb-long"}}, device="cpu",
                              api=_fake_hub(out))
    res = json.loads((tmp_path / "results/embed/hubcheck.json").read_text())
    assert res["local"] == str(out) and res["checks"]["sentence_transformers"]
    assert res["sentence_transformers"]["max_seq_length"] == res["sentence_transformers"]["max_seq_length_local"] == 8192


def test_hubcheck_fails_on_branch_with_stray_shards(tiny_dir, tmp_path, monkeypatch):
    from lumi_embed import hubcheck
    from lumi_embed.utils import EmbedError

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    out = save_embedder(load(tiny_dir), tmp_path / "pub", meta={"seed": 0}, dtype=torch.float32)
    monkeypatch.setattr(hubcheck, "MIN_COS", 0.98)
    api = _fake_hub(out, extra_files=["model-00001.safetensors"])  # shard que sobrou de outro modelo
    with pytest.raises(EmbedError, match="branches"):
        hubcheck.run_hubcheck({"hub": {"repo": str(out)}}, local=str(out), device="cpu", api=api)
    assert (tmp_path / "results/embed/hubcheck.json").exists()
